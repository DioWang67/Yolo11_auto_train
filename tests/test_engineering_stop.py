"""Stopping or closing waits for a safe point; it never kills the thread.

The engineering window gave the pipeline ten seconds and then terminated its
thread. A deployment that was killed there left its lock on the station, and
every later deployment timed out (reproduced 2026-12-31).
"""

from __future__ import annotations

import os
import threading
import time

import pytest
import yaml

pytest.importorskip("pytestqt")

if os.environ.get("DISPLAY", "") == "" and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
    pytest.skip("Qt GUI tests require DISPLAY or QT_QPA_PLATFORM=offscreen", allow_module_level=True)

import picture_tool.gui.pipeline_manager as pipeline_manager  # noqa: E402
import picture_tool.gui.task_thread as task_thread  # noqa: E402
import picture_tool.tasks.deploy as deploy_module  # noqa: E402
from picture_tool.gui.main_window import MainWindow  # noqa: E402
from picture_tool.runtime_pair_deployment import verify_runtime_pair  # noqa: E402
from test_deploy_cancel import _config, _run_dir, _station  # noqa: E402
from test_runtime_pair_deployment import _passing_comparison  # noqa: E402

STOPPING = "正在停止，完成目前步驟後結束"


class _Step:
    """The step that is running: it ends when the test says so."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.may_end = threading.Event()
        self.stops = 0
        self.work = lambda args: None

    def run(self, _tasks, _config, _logger, args, **_options) -> None:
        self.started.set()
        assert self.may_end.wait(20)
        self.work(args)


@pytest.fixture()
def step(monkeypatch) -> _Step:
    step = _Step()

    class Worker(task_thread.WorkerThread):
        def request_stop(self) -> None:
            step.stops += 1
            super().request_stop()

        def terminate(self) -> None:
            raise AssertionError("the thread was killed")

        def run(self) -> None:
            super().run()
            time.sleep(0.3)  # it closes its log files after its last signal

    monkeypatch.setattr(pipeline_manager, "WorkerThread", Worker)
    monkeypatch.setattr(task_thread.pipeline, "run_pipeline", step.run)
    return step


@pytest.fixture()
def gui(qtbot, tmp_path, monkeypatch, step):
    config_path = tmp_path / "pipeline.yaml"
    config_path.write_text(
        yaml.safe_dump({"pipeline": {"log_file": str(tmp_path / "pipeline.log")}}), encoding="utf-8"
    )
    monkeypatch.setattr(pipeline_manager.PipelineManager, "default_config_path", lambda self: config_path)
    window = MainWindow()  # not qtbot.addWidget: that deletes it before its thread has ended
    window.show()
    window.closed = []
    real_close_event = window.closeEvent

    def close_event(event) -> None:
        real_close_event(event)
        if event.isAccepted():
            window.closed.append(time.monotonic())

    monkeypatch.setattr(window, "closeEvent", close_event)
    window.start_btn.setEnabled(False)
    window.stop_btn.setEnabled(True)
    window.manager.start_pipeline(["deploy"])
    assert step.started.wait(10)
    yield window
    step.may_end.set()
    qtbot.waitUntil(lambda: window.manager.worker_thread is None, timeout=10_000)
    window.close()
    window.deleteLater()


def test_stop_never_waits_for_or_kills_the_worker(gui, step) -> None:
    before = time.monotonic()
    gui.manager.stop_pipeline()

    assert time.monotonic() - before < 0.5
    assert step.stops == 1
    assert gui.manager.is_running()


def test_a_stopped_run_does_not_read_as_an_error(gui, step, qtbot) -> None:
    gui.stop_pipeline()
    assert gui.status_label.text() == STOPPING
    assert not gui.start_btn.isEnabled(), "the step is still running"
    assert not gui.stop_btn.isEnabled()

    step.may_end.set()
    qtbot.waitUntil(lambda: gui.status_label.text() != STOPPING, timeout=5000)

    assert gui.status_label.text() == "Pipeline Stopped"
    assert gui.start_btn.isEnabled()


def test_the_next_run_can_fail_again_after_a_stop(gui, step, qtbot) -> None:
    gui.stop_pipeline()
    step.may_end.set()
    qtbot.waitUntil(lambda: gui.manager.worker_thread is None, timeout=5000)

    gui.on_pipeline_error("disk full")

    assert gui.status_label.text() == "Pipeline Error"


def test_a_stop_that_came_too_late_does_not_disable_the_next_one(gui, step, qtbot) -> None:
    """The run had succeeded, but the busy window had not heard of it when stop was pressed."""
    step.may_end.set()
    assert gui.manager.worker_thread.wait(5000)
    gui.manager.is_running = lambda: True
    gui.stop_pipeline()
    del gui.manager.is_running
    qtbot.waitUntil(lambda: gui.manager.worker_thread is None, timeout=5000)
    assert gui.status_label.text() == "Pipeline Completed"

    step.started.clear()
    step.may_end.clear()
    before = step.stops
    gui.manager.start_pipeline(["deploy"])
    assert step.started.wait(10)
    gui.stop_pipeline()

    assert step.stops == before + 1


def test_stop_with_nothing_running_lets_the_person_start_again(gui, step, qtbot) -> None:
    step.may_end.set()
    qtbot.waitUntil(lambda: gui.manager.worker_thread is None, timeout=5000)
    gui.start_btn.setEnabled(False)  # start was pressed while the last thread was still tidying up
    gui.stop_btn.setEnabled(True)

    gui.stop_btn.click()

    assert gui.start_btn.isEnabled()
    assert not gui.stop_btn.isEnabled()
    assert gui.status_label.text() != STOPPING


def test_closing_while_running_waits_for_the_safe_point(gui, step, qtbot) -> None:
    gui.close()
    qtbot.wait(300)
    assert gui.isVisible()
    assert gui.status_label.text() == STOPPING

    step.may_end.set()
    qtbot.waitUntil(lambda: bool(gui.closed), timeout=5000)

    assert not gui.isVisible()
    assert gui.manager.worker_thread is None, "the thread had ended before the window went"


def test_closing_while_the_thread_tidies_up_still_closes(gui, step, qtbot) -> None:
    gui.stop_pipeline()
    step.may_end.set()
    qtbot.waitUntil(lambda: gui.status_label.text() == "Pipeline Stopped", timeout=5000)
    assert gui.manager.is_running()

    gui.close()

    qtbot.waitUntil(lambda: bool(gui.closed), timeout=5000)


def test_stopping_or_closing_twice_changes_nothing(gui, step, qtbot) -> None:
    gui.stop_pipeline()
    gui.stop_pipeline()
    gui.close()
    gui.close()
    assert step.stops == 1
    assert gui.isVisible()

    step.may_end.set()
    qtbot.waitUntil(lambda: bool(gui.closed), timeout=5000)
    qtbot.wait(300)

    assert len(gui.closed) == 1


def test_a_stop_after_the_last_check_does_not_deny_the_deployment(gui, step, qtbot, tmp_path, monkeypatch) -> None:
    """The files are being written: the new model does go to the station."""
    _run_dir(tmp_path)
    station = _station(tmp_path)
    monkeypatch.setattr(
        deploy_module, "verify_runtime_pair",
        lambda runtime, training, **_options: verify_runtime_pair(
            runtime, training, comparison_runner=_passing_comparison
        ),
    )
    writing, go_on = threading.Event(), threading.Event()
    real_copy = deploy_module._DeploymentTransaction.copy_verified

    def slow_copy(self, *arguments, **options):
        writing.set()
        assert go_on.wait(10)
        return real_copy(self, *arguments, **options)

    monkeypatch.setattr(deploy_module._DeploymentTransaction, "copy_verified", slow_copy)
    before = (station / "config.yaml").read_bytes()
    step.work = lambda args: deploy_module.run_deploy(_config(tmp_path), args)
    step.may_end.set()
    assert writing.wait(10)

    gui.stop_pipeline()
    go_on.set()
    qtbot.waitUntil(lambda: gui.status_label.text() != STOPPING, timeout=5000)

    assert (station / "config.yaml").read_bytes() != before
    assert not [line for line in gui._log_history if "before deployment completed" in line]


def test_stopping_during_the_gate_leaves_the_station_as_it_was(gui, step, qtbot, tmp_path, monkeypatch) -> None:
    _run_dir(tmp_path)
    station = _station(tmp_path)
    before = {path: path.read_bytes() for path in station.rglob("*") if path.is_file()}
    monkeypatch.setattr(
        deploy_module, "verify_runtime_pair",
        lambda runtime, training, **_options: verify_runtime_pair(
            runtime, training, comparison_runner=_passing_comparison
        ),
    )
    gate, gate_ends = threading.Event(), threading.Event()
    real_resolve_version = deploy_module._resolve_version

    def while_locked(*arguments):
        gate.set()
        assert gate_ends.wait(10)
        return real_resolve_version(*arguments)

    monkeypatch.setattr(deploy_module, "_resolve_version", while_locked)
    step.work = lambda args: deploy_module.run_deploy(_config(tmp_path), args)
    step.may_end.set()
    assert gate.wait(10)
    assert (station / ".deploy.lock").is_dir()

    gui.stop_pipeline()
    gate_ends.set()
    qtbot.waitUntil(lambda: gui.status_label.text() != STOPPING, timeout=5000)

    assert gui.status_label.text() == "Pipeline Stopped"
    assert {path: path.read_bytes() for path in station.rglob("*") if path.is_file()} == before
    assert not (station / ".deploy.lock").exists()
