import json

import yaml

from picture_tool.eval.yolo_evaluator import _evaluate_gate
from picture_tool.tasks.deploy import TASKS, _load_evaluation_gate


def test_evaluation_gate_blocks_metric_below_threshold(tmp_path):
    config = {
        "yolo_evaluation": {
            "gate": {
                "enabled": True,
                "require_metrics": True,
                "min_precision": 0.8,
                "min_recall": 0.8,
                "min_map50": 0.8,
                "min_map50_95": 0.4,
            }
        }
    }

    report = _evaluate_gate(
        config,
        {"precision": 0.9, "recall": 0.7, "map50": 0.9, "map50_95": 0.5},
        tmp_path,
    )

    assert report.passed is False
    assert any("recall" in failure for failure in report.failures)
    assert json.loads(report.report_path.read_text(encoding="utf-8"))["passed"] is False


def test_evaluation_gate_blocks_regression_against_deployed_model(tmp_path):
    baseline = tmp_path / "deployment_manifest.yaml"
    baseline.write_text(
        yaml.safe_dump(
            {
                "evaluation_metrics": {
                    "precision": 0.9,
                    "recall": 0.9,
                    "map50": 0.9,
                    "map50_95": 0.6,
                }
            }
        ),
        encoding="utf-8",
    )
    config = {
        "yolo_evaluation": {
            "gate": {
                "enabled": True,
                "require_metrics": True,
                "max_regression": 0.05,
                "baseline_manifest": str(baseline),
            }
        }
    }

    report = _evaluate_gate(
        config,
        {"precision": 0.8, "recall": 0.9, "map50": 0.9, "map50_95": 0.6},
        tmp_path,
    )

    assert report.passed is False
    assert any("regressed" in failure for failure in report.failures)


def test_evaluation_gate_requires_complete_incumbent_metrics(tmp_path):
    config = {
        "yolo_evaluation": {
            "gate": {
                "enabled": True,
                "require_metrics": True,
                "require_baseline": True,
            }
        }
    }
    challenger = {
        "precision": 0.9,
        "recall": 0.9,
        "map50": 0.9,
        "map50_95": 0.6,
    }

    report = _evaluate_gate(config, challenger, tmp_path, baseline_metrics={})

    assert report.passed is False
    assert any("missing incumbent baseline metrics" in item for item in report.failures)


def test_evaluation_gate_uses_same_dataset_baseline_over_manifest(tmp_path):
    config = {
        "yolo_evaluation": {
            "gate": {
                "enabled": True,
                "require_baseline": True,
                "max_regression": 0.02,
                "baseline_manifest": str(tmp_path / "missing.yaml"),
            }
        }
    }
    challenger = {
        "precision": 0.9,
        "recall": 0.88,
        "map50": 0.9,
        "map50_95": 0.6,
    }
    incumbent = {
        "precision": 0.9,
        "recall": 0.92,
        "map50": 0.9,
        "map50_95": 0.6,
    }

    report = _evaluate_gate(
        config, challenger, tmp_path, baseline_metrics=incumbent
    )

    assert report.passed is False
    assert report.baseline_metrics == incumbent
    payload = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert payload["comparison_mode"] == "same_dataset"


def test_deploy_task_requires_yolo_evaluation():
    deploy_task = next(task for task in TASKS if task.name == "deploy")

    assert deploy_task.dependencies == ["yolo_evaluation"]


def test_evaluation_gate_records_what_it_judged(tmp_path):
    """The approval step deploys exactly these weights; the report shows the rest.

    Before 0.7.0 the gate result did not name the weights it judged (spec GAP-12),
    so deploy could only find "the newest run" again by modification time.
    """
    config = {"yolo_evaluation": {"gate": {"enabled": True, "min_precision": 0.8, "max_regression": 0.02}}}
    evidence = {
        "weights": str(tmp_path / "best.pt"),
        "weights_sha256": "a" * 64,
        "split": "test",
        "conf": 0.4,
        "per_class": {"J3": {"precision": 0.95, "recall": 1.0, "map50": 0.99, "map50_95": 0.7}},
    }

    report = _evaluate_gate(
        config,
        {"precision": 0.9, "recall": 0.9, "map50": 0.9, "map50_95": 0.6},
        tmp_path,
        evidence=evidence,
    )

    payload = json.loads(report.report_path.read_text(encoding="utf-8"))
    assert {key: payload[key] for key in evidence} == evidence
    assert payload["thresholds"] == {"precision": 0.8, "max_regression": 0.02}


def _evaluate_with_provenance(tmp_path, monkeypatch, rows):
    from unittest.mock import MagicMock

    from picture_tool.eval import yolo_evaluator

    run_dir = tmp_path / "runs" / "train"
    (run_dir / "weights").mkdir(parents=True)
    weights = run_dir / "weights" / "best.pt"
    weights.write_bytes(b"weights")
    dataset_dir = tmp_path / "split"
    dataset_dir.mkdir()
    (dataset_dir / "data.yaml").write_text("dummy: data", encoding="utf-8")
    if rows is not None:
        images = [{"split": split, "file_name": name} for split, name in rows]
        (dataset_dir / "training_provenance.json").write_text(json.dumps({"images": images}), encoding="utf-8")
    model = MagicMock()
    model.val.return_value = MagicMock(spec=["results_dict"], results_dict={})
    monkeypatch.setattr(yolo_evaluator, "YOLO", MagicMock(return_value=model))
    config = {
        "yolo_training": {"dataset_dir": str(dataset_dir)},
        "yolo_evaluation": {"weights": str(weights), "split": "test"},
    }

    yolo_evaluator.evaluate_yolo(config)

    return json.loads((run_dir / "evaluation_gate.json").read_text(encoding="utf-8"))


def test_the_evaluation_records_how_many_originals_it_judged(tmp_path, monkeypatch):
    """Augmented copies are not independent evidence; the approval sees the photos behind them."""
    rows = [("test", "a.jpg"), ("test", "a_aug_1.png"), ("test", "b.jpg"), ("val", "c.jpg")]

    payload = _evaluate_with_provenance(tmp_path, monkeypatch, rows)

    assert (payload["evaluated_images"], payload["evaluated_originals"]) == (3, 2)


def test_without_a_provenance_record_the_originals_are_recorded_as_unknown(tmp_path, monkeypatch):
    payload = _evaluate_with_provenance(tmp_path, monkeypatch, None)

    assert (payload["evaluated_images"], payload["evaluated_originals"]) == (None, None)


def test_per_class_metrics_follow_ultralytics_class_results():
    from picture_tool.eval.yolo_evaluator import _per_class_metrics

    class Box:
        def class_result(self, index):
            return ((0.9, 0.8, 0.85, 0.6), (1.0, 0.95, 0.99, 0.7))[index]

    class Results:
        box = Box()
        ap_class_index = [2, 0]
        names = {0: "J2-1", 1: "J2-2", 2: "C22A"}

    assert _per_class_metrics(Results()) == {
        "C22A": {"precision": 0.9, "recall": 0.8, "map50": 0.85, "map50_95": 0.6},
        "J2-1": {"precision": 1.0, "recall": 0.95, "map50": 0.99, "map50_95": 0.7},
    }
    assert _per_class_metrics(object()) == {}


def test_deploy_gate_loader_accepts_passed_report(tmp_path):
    (tmp_path / "evaluation_gate.json").write_text(
        json.dumps({"passed": True, "metrics": {"recall": 0.9}}),
        encoding="utf-8",
    )

    report = _load_evaluation_gate(tmp_path, required=True)

    assert report["metrics"]["recall"] == 0.9
