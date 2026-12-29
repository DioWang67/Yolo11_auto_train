"""A hidden job must not wait for ever once its annotation tool is gone.

While a job runs in the background nobody sees this window: a button or a list
on it is no way on. Until 0.9.0 closing the tool without finishing left the job
in waiting_annotation with a live worker, so it could not be resumed either.
"""

from unittest.mock import MagicMock

import pytest

pytest.importorskip("pytestqt")

from PyQt5.QtCore import Qt  # noqa: E402

from picture_tool.gui.annotation_panel import AnnotationPanel  # noqa: E402
from picture_tool.pending_annotations import (  # noqa: E402
    PendingAnnotationError,
    PendingAnnotationProgress,
    PendingProgressItem,
    PendingPromotionReport,
)

MODULE = "picture_tool.gui.annotation_panel"
NAMES = ["Black", "Red"]


@pytest.fixture()
def panel(qtbot, monkeypatch, tmp_path):
    """A job page whose tool has just closed; no window is shown."""
    manager = MagicMock()
    manager.config = {"yolo_training": {"class_names": NAMES}}
    widget = AnnotationPanel(manager=manager)
    qtbot.addWidget(widget)
    widget.operator_mode_enabled = True
    widget.operator_dataset_root = tmp_path / "data" / "Cable1" / "A"
    widget.operator_handoff_path = tmp_path / "handoff.json"
    widget.operator_class_names = tuple(NAMES)
    widget.annotation_classes = list(NAMES)
    widget.annotation_input_dir = tmp_path / "images"
    widget.annotation_output_dir = tmp_path / "labels"
    widget.operator_auto_launch_used = True
    monkeypatch.setattr(widget, "_refresh_operator_workspace", MagicMock())
    monkeypatch.setattr(widget, "_scan_annotation_progress", MagicMock())
    widget.labelimg_launcher = MagicMock(last_error="exit code 3")
    widget.labelimg_launcher.is_running.return_value = False
    widget.labelimg_launcher.process_exit_error.return_value = None
    widget.labelimg_launcher.completed_label_paths.return_value = []

    widget.promote = MagicMock()
    monkeypatch.setattr(f"{MODULE}.promote_completed_pending", widget.promote)
    monkeypatch.setattr(f"{MODULE}.find_label_count_mismatches", lambda *_a: ())
    widget.shown = MagicMock()
    monkeypatch.setattr(widget, "_tell_operator", widget.shown)
    widget.events = []
    widget.pending_ready.connect(lambda _path: widget.events.append("ready"))
    widget.pending_postponed.connect(
        lambda error: widget.events.append(("postponed", error))
    )
    return widget


def _saved(panel, monkeypatch, *, promoted, left, details=("尚未修改",)):
    panel.promote.return_value = PendingPromotionReport(
        promoted, left, 0, panel.operator_handoff_path
    )
    items = tuple(
        PendingProgressItem(
            f"board_{index}.jpg", "pending", details[index % len(details)]
        )
        for index in range(left)
    )
    monkeypatch.setattr(
        f"{MODULE}.inspect_pending_annotation_progress",
        lambda *_a: PendingAnnotationProgress(promoted + left, promoted, items),
    )


def test_closing_the_tool_without_finishing_leaves_the_batch_for_later(
    panel, monkeypatch
):
    _saved(panel, monkeypatch, promoted=0, left=5)

    panel._poll_operator_labelimg()

    assert panel.events == [("postponed", "")]
    title, text = panel.shown.call_args.args[1:3]
    assert "5 張" in title + text
    assert "開啟／繼續補標" in text


def test_the_message_counts_the_images_for_each_reason(panel, monkeypatch):
    """The file names are hashes; they tell an operator nothing."""
    _saved(panel, monkeypatch, promoted=0, left=5, details=("尚未修改", "尚未畫框"))

    panel._poll_operator_labelimg()

    text = panel.shown.call_args.args[2]
    assert "3 張：尚未修改" in text
    assert "2 張：尚未畫框" in text
    assert ".jpg" not in text


def test_a_long_list_of_reasons_is_cut(panel, monkeypatch):
    _saved(
        panel,
        monkeypatch,
        promoted=0,
        left=40,
        details=tuple(f"第 {line} 行格式錯誤" for line in range(40)),
    )

    panel._poll_operator_labelimg()

    text = panel.shown.call_args.args[2]
    assert text.count("格式錯誤") == 5
    assert "另外 35 張" in text


def test_finished_labels_join_before_the_rest_waits(panel, monkeypatch):
    _saved(panel, monkeypatch, promoted=3, left=2)

    panel._poll_operator_labelimg()

    # Loading the job again first is what updates its number of open labels.
    assert panel.events == ["ready", ("postponed", "")]
    assert "2 張" in "".join(panel.shown.call_args.args[1:3])


def test_a_finished_batch_goes_on_without_a_message(panel, monkeypatch):
    _saved(panel, monkeypatch, promoted=5, left=0)

    panel._poll_operator_labelimg()

    assert panel.events == ["ready"]
    panel.shown.assert_not_called()


def _tool_crashed(panel, monkeypatch):
    panel.labelimg_launcher.process_exit_error.return_value = "exit code 3"
    panel._poll_operator_labelimg()


def _saved_labels_unreadable(panel, monkeypatch):
    panel.labelimg_launcher.completed_label_paths.side_effect = OSError("exit code 3")
    panel._poll_operator_labelimg()


def _labels_refused(panel, monkeypatch):
    panel.promote.side_effect = PendingAnnotationError("exit code 3")
    panel._poll_operator_labelimg()


def _tool_missing(panel, monkeypatch):
    panel.labelimg_launcher.is_installed.return_value = False
    panel._launch_labelimg()


def _folder_not_ready(panel, monkeypatch):
    panel.labelimg_launcher.prepare_environment.return_value = False
    panel._launch_labelimg()


def _tool_does_not_start(panel, monkeypatch):
    panel.labelimg_launcher.launch.return_value = False
    panel._launch_labelimg()


def _classes_changed(panel, monkeypatch):
    panel.annotation_classes = list(reversed(NAMES))
    panel._poll_operator_labelimg()


FAILURES = [
    _tool_crashed,
    _saved_labels_unreadable,
    _labels_refused,
    _tool_missing,
    _folder_not_ready,
    _tool_does_not_start,
    _classes_changed,
]


@pytest.mark.parametrize("failure", FAILURES)
def test_a_failure_is_shown_and_the_job_says_why(panel, monkeypatch, failure):
    failure(panel, monkeypatch)

    panel.shown.assert_called_once()
    ((kind, error),) = panel.events
    assert kind == "postponed"
    assert error
    assert error in panel.shown.call_args.args[2]
    assert "開啟／繼續補標" in panel.shown.call_args.args[2]


@pytest.mark.parametrize(
    "failure", [_tool_missing, _folder_not_ready, _tool_does_not_start]
)
def test_a_launch_failure_outside_a_job_only_shows_the_message(
    panel, monkeypatch, failure
):
    panel.operator_mode_enabled = False

    failure(panel, monkeypatch)

    panel.shown.assert_called_once()
    assert "開啟／繼續補標" not in panel.shown.call_args.args[2]
    assert panel.events == []


def test_a_visible_window_lists_what_is_left_instead_of_a_message(
    panel, monkeypatch
):
    _saved(panel, monkeypatch, promoted=0, left=5)
    monkeypatch.setattr(panel, "_works_unseen", lambda: False)

    panel._poll_operator_labelimg()

    panel.shown.assert_not_called()
    assert not panel.complete_pending_btn.isHidden()


def test_a_message_from_a_hidden_window_stays_on_top_and_has_no_owner(
    qtbot, monkeypatch
):
    """An ordinary box of a hidden window opens under the inspection program."""
    from PyQt5.QtWidgets import QMessageBox

    boxes = []

    def _exec(box):
        boxes.append((box.parent(), bool(box.windowFlags() & Qt.WindowStaysOnTopHint)))
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "exec_", _exec)
    widget = AnnotationPanel(manager=MagicMock(config={}))
    qtbot.addWidget(widget)

    widget._tell_operator(QMessageBox.Warning, "補標還沒完成", "說明")

    assert boxes == [(None, True)]
