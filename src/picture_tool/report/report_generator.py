import csv
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, List

from picture_tool.split.dataset_splitter import split_source_counts


def _read_last_metrics(results_csv: Path) -> Dict[str, str]:
    metrics: Dict[str, str] = {}
    if not results_csv.exists():
        return metrics
    with open(results_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if not rows:
            return metrics
        last = rows[-1]
        # pick common keys if available
        for k in [
            "metrics/mAP50-95",
            "metrics/mAP50",
            "metrics/precision(B)",
            "metrics/recall(B)",
            "val/box_loss",
            "val/cls_loss",
            "val/dfl_loss",
            "lr/pg0",
        ]:
            if k in last:
                metrics[k] = last[k]
    return metrics


_GATED_METRICS = ("precision", "recall", "map50", "map50_95")


def _deployment_decision_lines(run_dir: Path) -> List[str]:
    """The evaluation gate's verdict, in the words the approval is made on.

    Read from ``evaluation_gate.json``, the same file the deploy gate and the
    approval step use, so the report cannot say something else than they do.
    """
    lines = ["## 部署判斷", ""]
    try:
        gate = json.loads((run_dir / "evaluation_gate.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        gate = None
    if not isinstance(gate, dict):
        return [*lines, "- 沒有評估結果：無法判斷是否可部署。"]

    passed = gate.get("passed") is True
    lines.append(
        "- 結果：**可以部署**（評估關卡通過，等工程同意後才會部署）"
        if passed
        else "- 結果：**不可部署**（評估關卡沒過）"
    )
    split, conf = gate.get("split"), gate.get("conf")
    if split is not None and conf is not None:
        lines.append(f"- 評估資料：{split} 切分、信心門檻 {float(conf):.2f}")
    lines.append(_evaluation_set_line(gate))
    sha = str(gate.get("weights_sha256") or "")
    if gate.get("weights"):
        lines.append(f"- 評估的權重：{Path(str(gate['weights'])).name}（sha256 {sha[:12] or '未記錄'}）")
    for failure in gate.get("failures") or []:
        lines.append(f"- 沒過的原因：{failure}")

    metrics = gate.get("metrics") or {}
    thresholds = gate.get("thresholds") or {}
    baseline = gate.get("baseline_metrics") or {}
    lines += ["", "| 指標 | 數值 | 門檻 | 目前上線模型 |", "| --- | --- | --- | --- |"]
    for key in _GATED_METRICS:
        if key not in metrics:
            continue
        threshold = f"≥ {float(thresholds[key]):.3f}" if key in thresholds else "—"
        incumbent = f"{float(baseline[key]):.3f}" if key in baseline else "—"
        lines.append(f"| {key} | {float(metrics[key]):.3f} | {threshold} | {incumbent} |")

    per_class = gate.get("per_class") or {}
    if per_class:
        lines += ["", "### 各類別", "", "| 類別 | precision | recall | mAP50 | mAP50-95 |", "| --- | --- | --- | --- | --- |"]
        for name, values in per_class.items():
            lines.append(
                f"| {name} | {float(values.get('precision', 0)):.3f} | {float(values.get('recall', 0)):.3f} | "
                f"{float(values.get('map50', 0)):.3f} | {float(values.get('map50_95', 0)):.3f} |"
            )
    return lines


def _evaluation_set_line(gate: dict) -> str:
    """How much evidence the verdict rests on: original photos, not augmented copies."""
    images, originals = gate.get("evaluated_images"), gate.get("evaluated_originals")
    if images is None or originals is None:
        return "- 評估圖片：原圖數沒有記錄，無法判斷這個結果有幾張照片支持。"
    return (
        f"- 評估圖片：{int(originals)} 張原圖（含增強共 {int(images)} 張）。"
        "原圖拍自幾片板子，系統無法確認；同一片板子重拍的照片會讓上面的指標偏樂觀。"
    )


def _split_image_counts(dataset_dir: Path) -> str:
    """``train=…, val=…, test=…``, naming the original photos when the split recorded them."""
    sources = split_source_counts(dataset_dir)
    parts = []
    for split in ("train", "val", "test"):
        counted = sources.get(split)
        if counted is not None:
            parts.append(f"{split}={counted.images}（原圖 {counted.originals}）")
        else:
            folder = dataset_dir / split / "images"
            parts.append(f"{split}={sum(1 for _ in folder.glob('*.*')) if folder.exists() else 0}")
    return ", ".join(parts)


def _candidate_runs(project: Path, name: str) -> List[Path]:
    if not project.exists():
        return []
    runs = [p for p in project.iterdir() if p.is_dir() and p.name.startswith(name)]
    # Prefer those with results.csv
    runs = [p for p in runs if (p / "results.csv").exists()]
    runs.sort(
        key=lambda p: (
            (p / "results.csv").stat().st_mtime
            if (p / "results.csv").exists()
            else p.stat().st_mtime
        ),
        reverse=True,
    )
    return runs


def generate_report(config: dict, logger: Optional[logging.Logger] = None) -> Path:
    """Generate a simple Markdown report from Ultralytics training artifacts."""
    logger = logger or logging.getLogger(__name__)

    ycfg = config.get("yolo_training", {})
    rcfg = config.get("report", {})
    dataset_dir = Path(
        str(ycfg.get("dataset_dir", "./datasets/split_dataset"))
    ).resolve()
    project = Path(str(ycfg.get("project", "./runs/detect"))).resolve()
    name = str(ycfg.get("name", "train"))
    # Select latest matching run (train, train2, ...)
    candidates = _candidate_runs(project, name)
    run_dir = (candidates[0] if candidates else (project / name)).resolve()
    output_root = Path(str(rcfg.get("output_dir", "./reports"))).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = output_root / f"report_{name}_{stamp}"
    report_dir.mkdir(parents=True, exist_ok=True)

    # Copy artifacts
    artifacts = [
        "results.png",
        "confusion_matrix.png",
        "PR_curve.png",
        "F1_curve.png",
        "P_curve.png",
        "R_curve.png",
        "labels.jpg",
    ]
    for fname in artifacts:
        src = run_dir / fname
        if src.exists() and rcfg.get("include_artifacts", True):
            shutil.copy(src, report_dir / fname)

    # Metrics from results.csv
    metrics = _read_last_metrics(run_dir / "results.csv")

    # Write Markdown report
    md = [
        f"# YOLO Report: {name}",
        "",
        f"- Run dir: {run_dir}",
        f"- Dataset: {dataset_dir}",
        f"- Images: {_split_image_counts(dataset_dir)}",
        "",
        *_deployment_decision_lines(run_dir),
        "",
        "## Metrics",
        "訓練最後一輪的驗證集數字，僅供參考；部署判斷看上面那段。",
        "",
    ]
    if metrics:
        for k, v in metrics.items():
            md.append(f"- {k}: {v}")
    else:
        md.append("- (No metrics found in results.csv)")

    md.extend(
        [
            "",
            "## Artifacts",
        ]
    )
    for fname in artifacts:
        if (report_dir / fname).exists():
            md.append(f"![{fname}]({(report_dir / fname).name})")

    report_path = report_dir / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    logger.info(f"Report generated: {report_path}")
    return report_path
