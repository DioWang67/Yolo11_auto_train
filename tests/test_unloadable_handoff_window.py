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
