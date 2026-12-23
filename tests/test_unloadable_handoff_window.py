"""A background worker that cannot read its handoff must say so on the job.

Before 0.6.4 it logged the error to its (hidden) window and quit with exit
code 0. Nothing had written the job's status yet, so the inference GUI showed
the job as queued (等待處理) for good.
"""

import json
import os
from pathlib import Path

import pytest

pytest.importorskip("pytestqt")

if os.environ.get("DISPLAY", "") == "" and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
    pytest.skip(
        "Qt GUI tests require DISPLAY or QT_QPA_PLATFORM=offscreen",
        allow_module_level=True,
    )

from picture_tool.gui.main_window import MainWindow  # noqa: E402
from picture_tool.gui.pipeline_manager import PipelineManager  # noqa: E402


@pytest.fixture()
def gui(qtbot, tmp_path, monkeypatch):
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text("pipeline: {}\n", encoding="utf-8")
    monkeypatch.setattr(PipelineManager, "default_config_path", lambda self: config_path)
    widget = MainWindow()
    qtbot.addWidget(widget)
    yield widget
    widget.close()


def _queued_job_with_bad_handoff(tmp_path: Path) -> Path:
    job_dir = tmp_path / "data" / ".operator_handoff" / "jobs" / "job-1"
    job_dir.mkdir(parents=True)
    handoff = job_dir / "handoff.json"
    handoff.write_text(json.dumps({"schema_version": 99, "job_id": "job-1"}), encoding="utf-8")
    (job_dir / "status.json").write_text(
        json.dumps({"schema_version": 1, "job_id": "job-1", "state": "queued"}),
        encoding="utf-8",
    )
    return handoff


def test_background_worker_marks_an_unreadable_job_failed_and_exits_non_zero(gui, tmp_path, monkeypatch):
    handoff = _queued_job_with_bad_handoff(tmp_path)
    gui._background_mode = True
    exits: list[int] = []
    monkeypatch.setattr(gui, "_request_background_exit", lambda exit_code=0: exits.append(exit_code))

    gui.apply_operator_handoff(handoff)

    status = json.loads((handoff.parent / "status.json").read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["message"]
    assert "schema" in status["error"].lower()
    assert exits == [1]


# -- the job's last state follows the station (0.7.1) -----------------------------------

SHA = "b" * 64


def _job_on_the_line(tmp_path: Path, gui, *, deployed_by_this_job: bool):
    """Put ``gui`` mid-way through an operator job for Cable1/A, job ``job-2``."""
    from types import SimpleNamespace

    import yaml

    job_dir = tmp_path / "data" / ".operator_handoff" / "jobs" / "job-2"
    job_dir.mkdir(parents=True)
    status_path = job_dir / "status.json"
    status_path.write_text(
        json.dumps({"schema_version": 1, "job_id": "job-2", "state": "deploying"}), encoding="utf-8"
    )
    models = tmp_path / "models"
    if deployed_by_this_job:
        station = models / "Cable1" / "A" / "yolo"
        station.mkdir(parents=True)
        (station / "deployment_manifest.yaml").write_text(
            yaml.safe_dump({"training_job_id": "job-2", "deployed_version": "1.0.8", "weight_sha256": SHA}),
            encoding="utf-8",
        )
    gui._operator_handoff_target = SimpleNamespace(product="Cable1", area="A")
    gui._operator_handoff = SimpleNamespace(status_path=status_path, inference_models_dir=models, job_id="job-2")
    gui._background_mode = True
    return status_path


def test_a_stop_during_the_deployment_still_reads_deployed(gui, tmp_path, monkeypatch):
    """The worker reports any requested stop as an error, even after deploy wrote the station."""
    status_path = _job_on_the_line(tmp_path, gui, deployed_by_this_job=True)
    gui._operator_cancel_requested = True
    monkeypatch.setattr(gui, "_request_background_exit", lambda exit_code=0: None)

    gui.on_pipeline_error("Training was stopped before deployment completed.")

    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["state"] == "deployed"
    assert status["deployed_version"] == "1.0.8"
    assert "已在寫入站點" in status["message"]


def test_a_clean_run_without_this_jobs_deployment_reads_failed(gui, tmp_path, monkeypatch):
    status_path = _job_on_the_line(tmp_path, gui, deployed_by_this_job=False)
    gui._operator_cancel_requested = False
    monkeypatch.setattr(gui, "_request_background_exit", lambda exit_code=0: None)

    gui.on_pipeline_finished()

    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert status["error"] == "部署沒有留下屬於本工作的紀錄"


def test_a_failed_retry_is_not_credited_with_an_earlier_runs_deployment(gui, tmp_path, monkeypatch):
    """Review finding 12-22: the same job's manifest from an earlier run stayed on the station."""
    status_path = _job_on_the_line(tmp_path, gui, deployed_by_this_job=True)
    gui._remember_deployment_at_start(gui._operator_handoff_target, gui._operator_handoff)
    gui._operator_cancel_requested = False
    monkeypatch.setattr(gui, "_request_background_exit", lambda exit_code=0: None)

    gui.on_pipeline_error("batch_inference failed: weights not found")

    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["state"] == "failed"
    assert "batch_inference" in status["error"]


# -- an operator job runs on a frozen config (no hot reload) -------------------------


def _capture_start(gui, monkeypatch, tmp_path):
    from picture_tool.pipeline import preflight

    original = tmp_path / "default_pipeline.yaml"
    original.write_text("yolo_training: {}\n", encoding="utf-8")
    monkeypatch.setattr(preflight.PreflightChecker, "run", lambda self, tasks, config: [])
    monkeypatch.setattr(gui.task_control, "get_selected_tasks", lambda: ["deploy"])
    monkeypatch.setattr(gui.config_panel, "get_product_override", lambda: "Cable1,A")
    monkeypatch.setattr(gui.config_panel, "get_config_path", lambda: str(original))
    captured: dict = {}

    def fake_start(tasks, config_override_path=None, product_override=None, include_dependencies=True, reload_config=True):
        captured.update(config_path=config_override_path, reload_config=reload_config)

    monkeypatch.setattr(gui.manager, "start_pipeline", fake_start)
    gui.manager.update_config({"yolo_training": {"deploy": {"enabled": True, "operator_job": True}}})
    return original, captured


def test_operator_start_freezes_config_and_disables_reload(gui, tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    import yaml

    original, captured = _capture_start(gui, monkeypatch, tmp_path)
    job_dir = tmp_path / "data" / ".operator_handoff" / "jobs" / "job-3"
    job_dir.mkdir(parents=True)
    status_path = job_dir / "status.json"
    status_path.write_text(json.dumps({"schema_version": 1, "job_id": "job-3", "state": "training"}), encoding="utf-8")
    gui._operator_handoff_target = SimpleNamespace(product="Cable1", area="A")
    gui._operator_handoff = SimpleNamespace(path=job_dir / "handoff.json", status_path=status_path, job_id="job-3")

    assert gui.start_pipeline() is True

    frozen = job_dir / "pipeline_config.yaml"
    assert yaml.safe_load(frozen.read_text(encoding="utf-8")) == gui.manager.config
    assert captured == {"config_path": str(frozen), "reload_config": False}
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["pipeline_config_sha256"] == hashlib.sha256(frozen.read_bytes()).hexdigest()
    assert status["state"] == "training"


def test_engineering_start_keeps_hot_reload(gui, tmp_path, monkeypatch):
    original, captured = _capture_start(gui, monkeypatch, tmp_path)
    gui._operator_handoff_target = None

    assert gui.start_pipeline() is True

    assert captured == {"config_path": str(original), "reload_config": True}
