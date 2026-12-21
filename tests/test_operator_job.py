from __future__ import annotations

import json
import socket
import time
from pathlib import Path

import pytest

from picture_tool.operator_job import (
    OperatorJobError,
    acquire_target_training_lock,
    clear_operator_job_process,
    fail_unloadable_job,
    refresh_operator_job_lease,
    release_target_training_lock,
    update_job_status,
)
from picture_tool.operator_job import main as operator_job_main


def test_job_status_updates_atomically_and_preserves_identity(tmp_path: Path) -> None:
    status = tmp_path / "jobs" / "job-1" / "status.json"
    status.parent.mkdir(parents=True)
    status.write_text(
        json.dumps({"job_id": "job-1", "created_at": "2026-07-15T00:00:00Z"}),
        encoding="utf-8",
    )

    update_job_status(
        status,
        state="training",
        message="training",
        progress=35,
    )

    payload = json.loads(status.read_text(encoding="utf-8"))
    assert payload["job_id"] == "job-1"
    assert payload["state"] == "training"
    assert payload["progress"] == 35
    assert payload["updated_at"]
    assert payload["training_process_id"] > 0
    assert payload["training_process_host"]
    assert payload["heartbeat_at"]
    assert not list(status.parent.glob("*.tmp"))


def test_target_lock_blocks_second_job_and_releases_cleanly(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    first = acquire_target_training_lock(
        data_root,
        product="Cable1",
        area="A",
        job_id="job-1",
        timeout_seconds=0,
    )

    with pytest.raises(OperatorJobError, match="active training job"):
        acquire_target_training_lock(
            data_root,
            product="Cable1",
            area="A",
            job_id="job-2",
            timeout_seconds=0,
        )

    release_target_training_lock(first)
    second = acquire_target_training_lock(
        data_root,
        product="Cable1",
        area="A",
        job_id="job-2",
        timeout_seconds=0,
    )
    release_target_training_lock(second)
    assert not second.path.exists()


def test_recent_lock_from_dead_local_process_is_recovered_immediately(
    tmp_path: Path, monkeypatch
) -> None:
    data_root = tmp_path / "data"
    lock_path = (
        data_root
        / ".operator_handoff"
        / "target_locks"
        / "Cable1--A.lock"
    )
    lock_path.mkdir(parents=True)
    (lock_path / "owner.json").write_text(
        json.dumps(
            {
                "job_id": "crashed-job",
                "pid": 43210,
                "host": socket.gethostname(),
                "created_at": "2026-07-22T00:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "picture_tool.operator_job._process_is_alive",
        lambda process_id: process_id != 43210,
    )

    recovered = acquire_target_training_lock(
        data_root,
        product="Cable1",
        area="A",
        job_id="retry-job",
        timeout_seconds=0,
    )

    owner = json.loads((recovered.path / "owner.json").read_text(encoding="utf-8"))
    assert owner["job_id"] == "retry-job"
    release_target_training_lock(recovered)


def test_heartbeat_refreshes_lock_status_and_returns_cancel_once(tmp_path: Path) -> None:
    data_root = tmp_path / "data"
    status_path = data_root / ".operator_handoff" / "jobs" / "job-1" / "status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        json.dumps({"job_id": "job-1", "state": "training"}),
        encoding="utf-8",
    )
    lock = acquire_target_training_lock(
        data_root,
        product="Cable1",
        area="A",
        job_id="job-1",
        timeout_seconds=0,
    )
    control_path = status_path.with_name("control.json")
    control_path.write_text(
        json.dumps(
            {
                "job_id": "job-1",
                "request_id": "cancel-1",
                "action": "cancel",
                "requested_at": "2026-07-22T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    request = refresh_operator_job_lease(
        status_path,
        job_id="job-1",
        lock=lock,
    )

    assert request is not None
    assert request.request_id == "cancel-1"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    owner = json.loads((lock.path / "owner.json").read_text(encoding="utf-8"))
    assert status["training_lease_id"] == lock.lease_id
    assert status["heartbeat_at"]
    assert owner["heartbeat_at"]

    update_job_status(
        status_path,
        state="cancelling",
        message="stopping",
        handled_control_request_id=request.request_id,
    )
    assert (
        refresh_operator_job_lease(status_path, job_id="job-1", lock=lock)
        is None
    )
    release_target_training_lock(lock)


def test_clear_process_lease_keeps_resumable_job_state(tmp_path: Path) -> None:
    status_path = tmp_path / "jobs" / "job-1" / "status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        json.dumps(
            {
                "job_id": "job-1",
                "state": "waiting_annotation",
                "training_process_id": 123,
                "training_process_host": "host",
                "heartbeat_at": "2026-07-22T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    clear_operator_job_process(status_path, job_id="job-1")

    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["state"] == "waiting_annotation"
    assert status["training_process_id"] == 0
    assert status["training_process_host"] == ""
    assert status["heartbeat_at"] == ""


def test_five_hundred_heartbeat_refreshes_remain_atomic_and_bounded(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data"
    status_path = data_root / ".operator_handoff" / "jobs" / "stress-job" / "status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        json.dumps({"job_id": "stress-job", "state": "training"}),
        encoding="utf-8",
    )
    lock = acquire_target_training_lock(
        data_root,
        product="Cable1",
        area="A",
        job_id="stress-job",
        timeout_seconds=0,
    )

    started = time.perf_counter()
    for _iteration in range(500):
        assert refresh_operator_job_lease(
            status_path,
            job_id="stress-job",
            lock=lock,
        ) is None
    elapsed_seconds = time.perf_counter() - started

    status = json.loads(status_path.read_text(encoding="utf-8"))
    owner = json.loads((lock.path / "owner.json").read_text(encoding="utf-8"))
    assert status["heartbeat_at"] == owner["heartbeat_at"]
    assert not list(status_path.parent.glob("*.tmp"))
    assert not list(lock.path.glob("*.tmp"))
    # The bound is for a refresh that blocks or retries, not for disk speed.
    # Each refresh is two fsync'd atomic writes, so these 1000 writes take
    # 7-12 s on a station disk and 8-21 s on windows-latest; the old 10 s
    # bound measured the runner and failed main twice on 2026-10-16. A
    # refresh that waited even one second would still overshoot 60 s
    # (120 ms per refresh) by eight times over.
    assert elapsed_seconds < 60.0
    release_target_training_lock(lock)


def _queued_job(tmp_path: Path, *, job_id: str = "job-1", **status: object) -> Path:
    """A job folder as the inference GUI leaves it: handoff + a queued status."""
    job_dir = tmp_path / "data" / ".operator_handoff" / "jobs" / job_id
    job_dir.mkdir(parents=True)
    handoff = job_dir / "handoff.json"
    handoff.write_text(json.dumps({"schema_version": 99, "job_id": job_id}), encoding="utf-8")
    payload = {"schema_version": 1, "job_id": job_id, "state": "queued", "message": "已排入"}
    payload.update(status)
    (job_dir / "status.json").write_text(json.dumps(payload), encoding="utf-8")
    return handoff


def test_unloadable_handoff_marks_its_queued_job_failed(tmp_path: Path) -> None:
    """Nothing else writes the status before the handoff loads; queued was forever."""
    handoff = _queued_job(tmp_path)

    written = fail_unloadable_job(handoff, message="無法讀取", error="schema 99 is not supported")

    assert written == (handoff.parent / "status.json").resolve()
    status = json.loads(written.read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["message"] == "無法讀取"
    assert status["error"] == "schema 99 is not supported"
    assert status["job_id"] == "job-1"


@pytest.mark.parametrize("state", ["failed", "cancelled", "waiting_feedback"])
def test_unloadable_handoff_replaces_an_earlier_outcome(tmp_path: Path, state: str) -> None:
    """A retried job keeps its old reason until a worker writes; this is the new one."""
    handoff = _queued_job(tmp_path, state=state, error="old reason")

    assert fail_unloadable_job(handoff, message="無法讀取", error="new reason") is not None
    status = json.loads((handoff.parent / "status.json").read_text(encoding="utf-8"))
    assert (status["state"], status["error"]) == ("failed", "new reason")


@pytest.mark.parametrize(
    "state", ["waiting_annotation", "preparing_dataset", "training", "evaluating", "deploying", "deployed"]
)
def test_unloadable_handoff_leaves_an_owned_or_finished_job_alone(tmp_path: Path, state: str) -> None:
    """These states have a training process recorded, or a result worth keeping."""
    handoff = _queued_job(tmp_path, state=state)
    before = (handoff.parent / "status.json").read_bytes()

    assert fail_unloadable_job(handoff, message="無法讀取", error="x") is None
    assert (handoff.parent / "status.json").read_bytes() == before


def test_only_if_queued_keeps_a_reason_already_recorded(tmp_path: Path) -> None:
    """The launcher's generic fallback must not overwrite the app's precise reason."""
    handoff = _queued_job(tmp_path, state="failed", error="schema 99 is not supported")

    assert fail_unloadable_job(handoff, message="啟動失敗", error="generic", only_if_queued=True) is None
    status = json.loads((handoff.parent / "status.json").read_text(encoding="utf-8"))
    assert status["error"] == "schema 99 is not supported"


@pytest.mark.parametrize(
    "layout",
    [
        "elsewhere/job-1/handoff.json",
        "data/.operator_handoff/other/job-1/handoff.json",
        "data/.operator_handoff/jobs/job-1/request.json",
    ],
)
def test_unloadable_handoff_writes_only_inside_a_job_folder(tmp_path: Path, layout: str) -> None:
    """The path comes from the command line; never write a status.json just anywhere."""
    handoff = tmp_path / layout
    handoff.parent.mkdir(parents=True)
    handoff.write_text("{}", encoding="utf-8")
    status_path = handoff.parent / "status.json"
    status_path.write_text(json.dumps({"job_id": "job-1", "state": "queued"}), encoding="utf-8")
    before = status_path.read_bytes()

    assert fail_unloadable_job(handoff, message="無法讀取", error="x") is None
    assert status_path.read_bytes() == before


def test_unloadable_handoff_needs_a_status_naming_the_same_job(tmp_path: Path) -> None:
    handoff = _queued_job(tmp_path, job_id="job-1")
    status_path = handoff.parent / "status.json"
    status_path.write_text(json.dumps({"job_id": "job-2", "state": "queued"}), encoding="utf-8")

    assert fail_unloadable_job(handoff, message="無法讀取", error="x") is None
    assert json.loads(status_path.read_text(encoding="utf-8"))["state"] == "queued"


def test_unloadable_handoff_without_a_status_file_writes_nothing(tmp_path: Path) -> None:
    handoff = _queued_job(tmp_path)
    (handoff.parent / "status.json").unlink()

    assert fail_unloadable_job(handoff, message="無法讀取", error="x") is None
    assert not (handoff.parent / "status.json").exists()


def test_launcher_runtime_check_failure_marks_the_job_failed(tmp_path: Path) -> None:
    """open_operator_training.bat calls this when picture_tool.doctor fails."""
    handoff = _queued_job(tmp_path, state="failed", error="an earlier attempt")

    assert operator_job_main(["fail-unloadable", str(handoff), "--reason", "runtime-check"]) == 0

    status = json.loads((handoff.parent / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["message"] == "訓練環境檢查失敗，未開始訓練"
    assert "--check" in status["error"]


def test_launcher_window_exit_fallback_keeps_the_windows_own_reason(tmp_path: Path) -> None:
    """The window records the precise reason and exits 1; the launcher then calls this."""
    queued = _queued_job(tmp_path, job_id="job-1")
    recorded = _queued_job(tmp_path, job_id="job-2", state="failed", error="schema 99 is not supported")

    assert operator_job_main(["fail-unloadable", str(queued), "--reason", "window-exit"]) == 0
    assert operator_job_main(["fail-unloadable", str(recorded), "--reason", "window-exit"]) == 1

    assert json.loads((queued.parent / "status.json").read_text(encoding="utf-8"))["state"] == "failed"
    assert json.loads((recorded.parent / "status.json").read_text(encoding="utf-8"))["error"] == (
        "schema 99 is not supported"
    )


def test_launcher_failure_outside_a_job_folder_changes_nothing(tmp_path: Path) -> None:
    """The launcher passes its first argument through; the layout check refuses a stray path."""
    stray = tmp_path / "handoff.json"
    stray.write_text("{}", encoding="utf-8")
    (tmp_path / "status.json").write_text(json.dumps({"state": "queued"}), encoding="utf-8")

    assert operator_job_main(["fail-unloadable", str(stray), "--reason", "runtime-check"]) == 1
    assert json.loads((tmp_path / "status.json").read_text(encoding="utf-8")) == {"state": "queued"}
