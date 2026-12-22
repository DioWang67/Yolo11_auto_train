"""New-model jobs stop for an engineer's approval before they deploy.

The first worker run trains, evaluates and writes the report, then records a
*candidate* (the weights the evaluation judged, their sha256, the evaluation
result and the report) and leaves the job ``awaiting_approval``. Nothing is
deployed. The inference GUI shows the candidate; an engineer approves it by
writing ``control.json`` (``approve_deploy``, naming the weights' sha256) and
starting the worker again, which then deploys exactly those weights.

Status stays single-writer (training) and control stays single-writer
(inference), as for cancellation (``operator_job``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

AWAITING_APPROVAL = "awaiting_approval"
APPROVE_DEPLOY = "approve_deploy"
#: Retraining keeps its own check before going live (the candidate release).
APPROVAL_REQUIRED_JOB_KINDS = frozenset({"new_model"})
EVALUATION_GATE_FILENAME = "evaluation_gate.json"
_SHA256_LENGTH = 64


class DeployApprovalError(RuntimeError):
    """The approval does not match the candidate, or the candidate changed."""


class DeployApprovalMissing(DeployApprovalError):
    """No approval is waiting; the job is left as it is."""


def requires_approval(job_kind: str) -> bool:
    """Whether a job of ``job_kind`` stops for approval before deploying."""
    return str(job_kind or "").strip().lower() in APPROVAL_REQUIRED_JOB_KINDS


@dataclass(frozen=True)
class DeployCandidate:
    """The weights one evaluation judged, and what it concluded about them."""

    weights: Path
    weights_sha256: str
    evaluation: dict[str, Any]
    report: Path | None

    @property
    def run_dir(self) -> Path:
        return self.weights.parent.parent

    def to_status(self) -> dict[str, Any]:
        """The ``candidate`` field of the job's ``status.json``."""
        evaluation = self.evaluation
        return {
            "weights": str(self.weights),
            "weights_sha256": self.weights_sha256,
            "run_dir": str(self.run_dir),
            "report": str(self.report) if self.report else "",
            "evaluation": {
                key: evaluation.get(key)
                for key in (
                    "passed",
                    "metrics",
                    "baseline_metrics",
                    "thresholds",
                    "failures",
                    "per_class",
                    "split",
                    "conf",
                    "evaluated_images",
                    "evaluated_originals",
                )
            },
        }


def load_deploy_candidate(run_dir: Path, report_root: Path | None = None) -> DeployCandidate:
    """Read the candidate from a run's ``evaluation_gate.json``.

    The evaluation names the weights it judged and their sha256; the file on
    disk must still have that sha256.

    Raises:
        DeployApprovalError: If the evaluation result is missing, did not pass,
            does not name its weights, or the weights changed since.
    """
    gate_path = Path(run_dir) / EVALUATION_GATE_FILENAME
    evaluation = _read_mapping(gate_path)
    if not evaluation:
        raise DeployApprovalError(f"No evaluation result to approve: {gate_path}")
    if evaluation.get("passed") is not True:
        raise DeployApprovalError("The evaluation did not pass; there is nothing to approve.")
    weights = Path(str(evaluation.get("weights") or ""))
    expected = str(evaluation.get("weights_sha256") or "").strip().lower()
    if not weights.name or len(expected) != _SHA256_LENGTH:
        raise DeployApprovalError(f"The evaluation result does not name the weights it judged: {gate_path}")
    _require_unchanged(weights, expected)
    return DeployCandidate(
        weights=weights.resolve(),
        weights_sha256=expected,
        evaluation=evaluation,
        report=_report_for_run(weights.parent.parent.resolve(), report_root),
    )


@dataclass(frozen=True)
class DeployApproval:
    """An engineer's approval, checked against the candidate it names."""

    request_id: str
    weights: Path
    weights_sha256: str


def read_deploy_approval(status_path: Path, job_id: str) -> DeployApproval:
    """Check the pending approval against the recorded candidate.

    Raises:
        DeployApprovalMissing: The job is not awaiting approval, or no
            approval request is pending for it.
        DeployApprovalError: The approval names other weights, or the
            candidate's weights changed on disk.
    """
    status = _read_mapping(Path(status_path))
    state = str(status.get("state") or "")
    if state != AWAITING_APPROVAL:
        raise DeployApprovalMissing(f"The job is not awaiting approval (state: {state or 'unknown'}).")
    control = _read_mapping(Path(status_path).with_name("control.json"))
    request_id = str(control.get("request_id") or "").strip()
    if (
        str(control.get("job_id") or "") != job_id
        or str(control.get("action") or "").strip().lower() != APPROVE_DEPLOY
        or not request_id
        or request_id == str(status.get("handled_control_request_id") or "")
    ):
        raise DeployApprovalMissing("No approval to deploy is pending for this job.")
    candidate = status.get("candidate")
    if not isinstance(candidate, dict):
        raise DeployApprovalError("The job records no candidate to deploy.")
    recorded = str(candidate.get("weights_sha256") or "").strip().lower()
    approved = str(control.get("approved_weight_sha256") or "").strip().lower()
    if not recorded or approved != recorded:
        raise DeployApprovalError(
            "The approval names other weights than the evaluated candidate "
            f"(approved {approved[:12] or 'none'}, candidate {recorded[:12] or 'none'})."
        )
    weights = Path(str(candidate.get("weights") or ""))
    _require_unchanged(weights, recorded)
    return DeployApproval(request_id=request_id, weights=weights.resolve(), weights_sha256=recorded)


def _require_unchanged(weights: Path, expected_sha256: str) -> None:
    if not weights.is_file():
        raise DeployApprovalError(f"The evaluated weights are gone: {weights}")
    actual = _sha256(weights)
    if actual != expected_sha256:
        raise DeployApprovalError(
            f"The evaluated weights changed since the evaluation ({expected_sha256[:12]} -> {actual[:12]}): {weights}"
        )


def _report_for_run(run_dir: Path, report_root: Path | None) -> Path | None:
    """The newest report written for ``run_dir`` (it names its run dir)."""
    if report_root is None or not report_root.is_dir():
        return None
    marker = f"- Run dir: {run_dir}"
    reports = sorted(report_root.glob("report_*/report.md"), key=lambda path: path.stat().st_mtime, reverse=True)
    for report in reports:
        try:
            if marker in report.read_text(encoding="utf-8").splitlines():
                return report.resolve()
        except (OSError, UnicodeDecodeError):
            continue
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_mapping(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return dict(payload) if isinstance(payload, dict) else {}
