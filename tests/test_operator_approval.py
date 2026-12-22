from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from picture_tool.operator_approval import (
    AWAITING_APPROVAL,
    DeployApprovalError,
    DeployApprovalMissing,
    load_deploy_candidate,
    read_deploy_approval,
    requires_approval,
)


def _run(tmp_path: Path, *, passed: bool = True, content: bytes = b"weights-v1") -> Path:
    run_dir = tmp_path / "runs" / "NewPCB" / "A" / "train"
    (run_dir / "weights").mkdir(parents=True)
    weights = run_dir / "weights" / "best.pt"
    weights.write_bytes(content)
    gate = {
        "passed": passed,
        "metrics": {"precision": 0.97, "recall": 0.95, "map50": 0.98, "map50_95": 0.7},
        "baseline_metrics": {},
        "thresholds": {"precision": 0.8, "recall": 0.9},
        "failures": [] if passed else ["recall=0.80 is below 0.90"],
        "per_class": {"J3": {"precision": 1.0, "recall": 0.9, "map50": 0.95, "map50_95": 0.6}},
        "split": "test",
        "conf": 0.4,
        "weights": str(weights),
        "weights_sha256": hashlib.sha256(content).hexdigest(),
    }
    (run_dir / "evaluation_gate.json").write_text(json.dumps(gate), encoding="utf-8")
    return run_dir


def _report(tmp_path: Path, run_dir: Path, name: str) -> Path:
    report = tmp_path / "reports" / name / "report.md"
    report.parent.mkdir(parents=True)
    report.write_text(f"# YOLO Report: train\n\n- Run dir: {run_dir.resolve()}\n", encoding="utf-8")
    return report


def test_only_new_model_jobs_stop_for_approval():
    assert requires_approval("new_model")
    assert not requires_approval("retrain")
    assert not requires_approval("")


def test_the_candidate_is_what_the_evaluation_judged(tmp_path):
    run_dir = _run(tmp_path)
    _report(tmp_path, tmp_path / "elsewhere", "report_train_1")
    report = _report(tmp_path, run_dir, "report_train_2")

    candidate = load_deploy_candidate(run_dir, tmp_path / "reports")

    status = candidate.to_status()
    assert status["weights"] == str((run_dir / "weights" / "best.pt").resolve())
    assert status["weights_sha256"] == hashlib.sha256(b"weights-v1").hexdigest()
    assert status["report"] == str(report.resolve())
    assert status["evaluation"]["passed"] is True
    assert status["evaluation"]["per_class"]["J3"]["recall"] == 0.9
    assert status["evaluation"]["thresholds"] == {"precision": 0.8, "recall": 0.9}


def test_the_candidate_carries_how_many_originals_were_judged(tmp_path):
    run_dir = _run(tmp_path)
    gate_path = run_dir / "evaluation_gate.json"
    gate = json.loads(gate_path.read_text(encoding="utf-8"))
    gate.update(evaluated_images=99, evaluated_originals=10)
    gate_path.write_text(json.dumps(gate), encoding="utf-8")

    evaluation = load_deploy_candidate(run_dir).to_status()["evaluation"]

    assert (evaluation["evaluated_images"], evaluation["evaluated_originals"]) == (99, 10)


def test_a_failed_evaluation_has_nothing_to_approve(tmp_path):
    with pytest.raises(DeployApprovalError, match="did not pass"):
        load_deploy_candidate(_run(tmp_path, passed=False))


def test_a_candidate_whose_weights_changed_is_refused(tmp_path):
    run_dir = _run(tmp_path)
    (run_dir / "weights" / "best.pt").write_bytes(b"retrained")
    with pytest.raises(DeployApprovalError, match="changed"):
        load_deploy_candidate(run_dir)


def test_an_evaluation_that_names_no_weights_is_refused(tmp_path):
    run_dir = _run(tmp_path)
    gate = json.loads((run_dir / "evaluation_gate.json").read_text(encoding="utf-8"))
    del gate["weights_sha256"]
    (run_dir / "evaluation_gate.json").write_text(json.dumps(gate), encoding="utf-8")
    with pytest.raises(DeployApprovalError, match="does not name"):
        load_deploy_candidate(run_dir)


def _awaiting(tmp_path: Path, **control) -> Path:
    run_dir = _run(tmp_path)
    candidate = load_deploy_candidate(run_dir).to_status()
    job_dir = tmp_path / "jobs" / "nm-1"
    job_dir.mkdir(parents=True)
    status_path = job_dir / "status.json"
    status_path.write_text(
        json.dumps({"job_id": "nm-1", "state": AWAITING_APPROVAL, "candidate": candidate}), encoding="utf-8"
    )
    if control:
        payload = {
            "job_id": "nm-1",
            "request_id": "req-1",
            "action": "approve_deploy",
            "approved_weight_sha256": candidate["weights_sha256"],
        }
        payload.update(control)
        (job_dir / "control.json").write_text(json.dumps(payload), encoding="utf-8")
    return status_path


def test_an_approval_naming_the_candidate_deploys_it(tmp_path):
    status_path = _awaiting(tmp_path, approve=True)

    approval = read_deploy_approval(status_path, "nm-1")

    assert approval.request_id == "req-1"
    assert approval.weights_sha256 == hashlib.sha256(b"weights-v1").hexdigest()
    assert approval.weights.name == "best.pt"


@pytest.mark.parametrize(
    "control",
    [
        {},  # no control.json at all
        {"action": "decline_deploy"},
        {"action": "cancel"},
        {"job_id": "nm-2"},
        {"request_id": ""},
    ],
)
def test_without_a_pending_approval_the_job_is_left_alone(tmp_path, control):
    status_path = _awaiting(tmp_path, **({"approve": True, **control} if control else {}))
    with pytest.raises(DeployApprovalMissing):
        read_deploy_approval(status_path, "nm-1")


def test_an_approval_already_handled_is_not_used_twice(tmp_path):
    status_path = _awaiting(tmp_path, approve=True)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["handled_control_request_id"] = "req-1"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(DeployApprovalMissing):
        read_deploy_approval(status_path, "nm-1")


def test_a_job_not_awaiting_approval_is_left_alone(tmp_path):
    status_path = _awaiting(tmp_path, approve=True)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    status["state"] = "deployed"
    status_path.write_text(json.dumps(status), encoding="utf-8")
    with pytest.raises(DeployApprovalMissing, match="not awaiting"):
        read_deploy_approval(status_path, "nm-1")


def test_an_approval_for_other_weights_is_refused(tmp_path):
    status_path = _awaiting(tmp_path, approved_weight_sha256="b" * 64)
    with pytest.raises(DeployApprovalError, match="other weights"):
        read_deploy_approval(status_path, "nm-1")


def test_weights_changed_after_approval_are_refused(tmp_path):
    status_path = _awaiting(tmp_path, approve=True)
    (tmp_path / "runs" / "NewPCB" / "A" / "train" / "weights" / "best.pt").write_bytes(b"retrained")
    with pytest.raises(DeployApprovalError, match="changed"):
        read_deploy_approval(status_path, "nm-1")
