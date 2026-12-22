"""The report says whether the model may be deployed, and why, per class.

An engineer approves a new model from this report (operator_approval); before
0.7.0 it only listed the last validation-epoch metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

from picture_tool.report.report_generator import generate_report


def _run(tmp_path: Path, gate: dict | None) -> dict:
    project = tmp_path / "runs" / "NewPCB" / "A"
    run_dir = project / "train"
    run_dir.mkdir(parents=True)
    (run_dir / "results.csv").write_text("metrics/precision(B),metrics/recall(B)\n0.9,0.8\n", encoding="utf-8")
    if gate is not None:
        (run_dir / "evaluation_gate.json").write_text(json.dumps(gate), encoding="utf-8")
    return {
        "yolo_training": {"project": str(project), "name": "train", "dataset_dir": str(tmp_path / "split")},
        "report": {"output_dir": str(project / "reports"), "include_artifacts": False},
    }


PASSED = {
    "passed": True,
    "metrics": {"precision": 0.97, "recall": 0.95, "map50": 0.98, "map50_95": 0.71},
    "baseline_metrics": {},
    "thresholds": {"precision": 0.8, "recall": 0.9, "map50": 0.8, "map50_95": 0.5, "max_regression": 0.02},
    "failures": [],
    "per_class": {
        "J3": {"precision": 1.0, "recall": 0.9, "map50": 0.95, "map50_95": 0.6},
        "C22A": {"precision": 0.93, "recall": 1.0, "map50": 0.99, "map50_95": 0.8},
    },
    "split": "test",
    "conf": 0.4,
    "weights": "D:/runs/NewPCB/A/train/weights/best.pt",
    "weights_sha256": "0123456789abcdef" * 4,
}


def test_a_passed_evaluation_reads_as_deployable_with_its_numbers(tmp_path):
    report = generate_report(_run(tmp_path, PASSED)).read_text(encoding="utf-8")

    assert "## 部署判斷" in report
    assert "可以部署" in report
    assert "0123456789ab" in report  # which weights were judged
    assert "| precision | 0.970 | ≥ 0.800 |" in report
    assert "| J3 | 1.000 | 0.900 | 0.950 | 0.600 |" in report
    assert "test" in report and "0.40" in report


def test_a_failed_evaluation_reads_as_not_deployable_with_the_reasons(tmp_path):
    gate = dict(PASSED, passed=False, failures=["recall=0.8500 is below 0.9000"])
    report = generate_report(_run(tmp_path, gate)).read_text(encoding="utf-8")

    assert "不可部署" in report
    assert "recall=0.8500 is below 0.9000" in report


def test_without_an_evaluation_the_report_says_so(tmp_path):
    report = generate_report(_run(tmp_path, None)).read_text(encoding="utf-8")

    assert "## 部署判斷" in report
    assert "沒有評估結果" in report


def test_the_judgement_says_how_many_originals_it_rests_on(tmp_path):
    gate = dict(PASSED, evaluated_images=99, evaluated_originals=10)
    report = generate_report(_run(tmp_path, gate)).read_text(encoding="utf-8")

    assert "10 張原圖（含增強共 99 張）" in report
    assert "幾片板子" in report


def test_unrecorded_originals_are_said_not_hidden(tmp_path):
    report = generate_report(_run(tmp_path, PASSED)).read_text(encoding="utf-8")

    assert "原圖數沒有記錄" in report


def test_the_image_counts_name_the_originals_behind_each_split(tmp_path):
    config = _run(tmp_path, PASSED)
    split_dir = tmp_path / "split"
    split_dir.mkdir()
    rows = [
        ("test", "a.jpg"),
        ("test", "a_aug_1.png"),
        ("test", "b.jpg"),
        ("train", "c.jpg"),
        ("train", "c_aug_1.png"),
        ("train", "c_aug_2.png"),
    ]
    images = [{"split": split, "file_name": name} for split, name in rows]
    (split_dir / "training_provenance.json").write_text(json.dumps({"images": images}), encoding="utf-8")

    report = generate_report(config).read_text(encoding="utf-8")

    assert "train=3（原圖 1）" in report
    assert "test=3（原圖 2）" in report
