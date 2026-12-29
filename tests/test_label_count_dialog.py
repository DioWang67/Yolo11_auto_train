import hashlib
from unittest.mock import MagicMock

import pytest

pytest.importorskip("pytestqt")

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QPixmap
from PyQt5.QtWidgets import QDialog

from picture_tool.gui.annotation_panel import AnnotationPanel
from picture_tool.gui.label_count_dialog import (
    GO_BACK,
    PREVIEW_SIZE,
    LabelCountDialog,
    render_label_preview,
)
from picture_tool.pending_annotations import (
    LabelCountMismatch,
    PendingAnnotationError,
    PendingPromotionReport,
)

NAMES = ["Black", "Red"]


def _mismatch(tmp_path, label_text="1 0.5 0.5 0.02 0.1\n", *, image=True):
    image_path = tmp_path / "核對影像.png"
    if image:
        picture = QPixmap(1200, 800)
        picture.fill(QColor("white"))
        assert picture.save(str(image_path))
    label_path = tmp_path / "board.txt"
    label_path.write_text(label_text, encoding="utf-8")
    return LabelCountMismatch(
        sample_id="sample1",
        image_path=image_path,
        label_path=label_path,
        label_text=label_text,
        label_sha256=hashlib.sha256(label_path.read_bytes()).hexdigest(),
        missing={"Black": 2},
        extra={},
    )


@pytest.fixture
def dialog(qtbot, tmp_path):
    shown = LabelCountDialog(_mismatch(tmp_path), NAMES, 1, 3)
    qtbot.addWidget(shown)
    shown.show()
    qtbot.waitExposed(shown)
    return shown


def test_the_question_says_what_differs(dialog):
    assert dialog.difference_label.text() == "少 Black 2 個"
    assert dialog.preview_label.pixmap() is not None


@pytest.mark.parametrize(
    ("key", "answer"),
    [
        (Qt.Key_Escape, QDialog.Rejected),
        (Qt.Key_Return, GO_BACK),
        (Qt.Key_Enter, GO_BACK),
    ],
)
def test_no_key_press_keeps_the_label(qtbot, dialog, key, answer):
    with qtbot.waitSignal(dialog.finished) as closed:
        qtbot.keyClick(dialog, key)

    assert closed.args == [answer]


def test_going_back_differs_from_leaving_the_question_open(qtbot, dialog):
    with qtbot.waitSignal(dialog.finished) as closed:
        qtbot.mouseClick(dialog.correct_button, Qt.LeftButton)

    assert closed.args == [GO_BACK]
    assert GO_BACK not in {QDialog.Accepted, QDialog.Rejected}


def test_the_question_says_how_to_answer_later(dialog):
    assert "開啟／繼續補標" in dialog.later_label.text()


def test_closing_the_window_does_not_keep_the_label(qtbot, dialog):
    with qtbot.waitSignal(dialog.finished) as closed:
        dialog.close()

    assert closed.args == [QDialog.Rejected]


def test_only_the_explicit_button_keeps_the_label(qtbot, dialog):
    with qtbot.waitSignal(dialog.finished) as closed:
        qtbot.mouseClick(dialog.keep_button, Qt.LeftButton)

    assert closed.args == [QDialog.Accepted]


def test_the_question_stays_above_the_inspection_screen(dialog):
    # The training program runs hidden behind the inspection program, so an
    # ordinary window would open where nobody sees it.
    assert dialog.windowFlags() & Qt.WindowStaysOnTopHint


def test_an_image_that_cannot_be_shown_cannot_be_confirmed(qtbot, tmp_path):
    shown = LabelCountDialog(_mismatch(tmp_path, image=False), NAMES, 1, 1)
    qtbot.addWidget(shown)

    assert not shown.keep_button.isEnabled()
    assert "影像無法開啟" in shown.preview_label.text()


@pytest.mark.parametrize(
    "label_text",
    [
        "",
        "0 0.01 0.01 0.02 0.02\n",
        "0 0.2 0.5 0.1 0.2\n1 0.99 0.99 0.02 0.02\n",
        "1 0.5 0.5 1.0 1.0\n",
    ],
    ids=["no box", "corner", "far apart", "whole image"],
)
def test_the_preview_fits_whatever_the_boxes(qtbot, tmp_path, label_text):
    mismatch = _mismatch(tmp_path, label_text)

    preview = render_label_preview(mismatch.image_path, label_text, NAMES)

    assert preview is not None
    assert 0 < preview.width() <= PREVIEW_SIZE.width()
    assert 0 < preview.height() <= PREVIEW_SIZE.height()


@pytest.fixture
def panel(qtbot, monkeypatch, tmp_path):
    """The annotation page with one job loaded and its file work replaced."""

    class EmptySettings:
        def value(self, key, default=None, **kwargs):
            return default

        def setValue(self, key, value):
            return None

    module = "picture_tool.gui.annotation_panel"
    monkeypatch.setattr(f"{module}.QtCore.QSettings", EmptySettings)
    manager = MagicMock()
    manager.config = {"yolo_training": {"class_names": NAMES}}
    widget = AnnotationPanel(manager=manager)
    qtbot.addWidget(widget)
    widget.operator_dataset_root = tmp_path / "data" / "Cable1" / "A"
    widget.operator_handoff_path = tmp_path / "handoff.json"
    widget.operator_class_names = tuple(NAMES)
    widget.annotation_classes = list(NAMES)
    monkeypatch.setattr(widget, "_refresh_operator_workspace", MagicMock())
    monkeypatch.setattr(widget, "_scan_annotation_progress", MagicMock())
    monkeypatch.setattr(widget, "_launch_labelimg", MagicMock())
    monkeypatch.setattr(widget, "_tell_operator", MagicMock())
    widget.operator_auto_launch_used = True
    widget.calls = MagicMock()
    widget.calls.promote.return_value = PendingPromotionReport(
        0, 1, 0, widget.operator_handoff_path
    )
    monkeypatch.setattr(f"{module}.confirm_label_counts", widget.calls.confirm)
    monkeypatch.setattr(f"{module}.promote_completed_pending", widget.calls.promote)
    monkeypatch.setattr(
        f"{module}.find_label_count_mismatches", widget.calls.find
    )
    monkeypatch.setattr(f"{module}.LabelCountDialog", widget.calls.dialog)
    return widget


def test_each_difference_is_asked_before_anything_is_promoted(panel, tmp_path):
    kept, corrected = _mismatch(tmp_path), _mismatch(tmp_path, "0 0.5 0.5 0.1 0.1\n")
    panel.calls.find.return_value = (kept, corrected)
    panel.calls.dialog.return_value.exec_.side_effect = [QDialog.Accepted, GO_BACK]

    panel._complete_operator_pending(automatic=True)

    assert [call.args[2:4] for call in panel.calls.dialog.call_args_list] == [
        (1, 2),
        (2, 2),
    ]
    panel.calls.confirm.assert_called_once_with(kept, panel.operator_handoff_path)
    names = [name for name, _args, _kwargs in panel.calls.mock_calls]
    assert names.index("confirm") < names.index("promote")


def test_nothing_is_asked_when_every_label_fits(panel):
    panel.calls.find.return_value = ()

    panel._complete_operator_pending(automatic=True)

    panel.calls.dialog.assert_not_called()
    panel.calls.promote.assert_called_once()


def test_a_failed_confirmation_promotes_nothing_and_is_shown(panel, tmp_path):
    panel.calls.find.return_value = (_mismatch(tmp_path),)
    panel.calls.dialog.return_value.exec_.return_value = QDialog.Accepted
    panel.calls.confirm.side_effect = PendingAnnotationError("標註已經改過")

    panel._complete_operator_pending(automatic=True)

    panel.calls.promote.assert_not_called()
    assert "標註已經改過" in panel._tell_operator.call_args.args[2]


def _answer(panel, *answers, promoted):
    panel.calls.dialog.return_value.exec_.side_effect = answers
    panel.calls.promote.return_value = PendingPromotionReport(
        promoted, 1, 0, panel.operator_handoff_path
    )


@pytest.mark.parametrize("automatic", [True, False])
def test_going_back_reopens_the_annotation_tool(
    panel, qtbot, tmp_path, monkeypatch, automatic
):
    warned = MagicMock()
    monkeypatch.setattr("picture_tool.gui.annotation_panel.QMessageBox.warning", warned)
    panel.calls.find.return_value = (_mismatch(tmp_path),)
    _answer(panel, GO_BACK, promoted=0)

    panel._complete_operator_pending(automatic=automatic)

    qtbot.waitUntil(lambda: panel._launch_labelimg.called, timeout=2000)
    warned.assert_not_called()


def test_going_back_reopens_the_tool_after_the_other_labels_moved_on(
    panel, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        "picture_tool.gui.annotation_panel.QMessageBox.information", MagicMock()
    )
    panel.calls.find.return_value = (_mismatch(tmp_path),)
    _answer(panel, GO_BACK, promoted=2)
    # The job is loaded again on this signal, which opens the tool if it is due.
    due = []
    panel.pending_ready.connect(lambda _p: due.append(not panel.operator_auto_launch_used))

    panel._complete_operator_pending(automatic=True)

    assert due == [True]


def test_keeping_every_label_does_not_reopen_the_tool(panel, tmp_path):
    panel.calls.find.return_value = (_mismatch(tmp_path),)
    _answer(panel, QDialog.Accepted, promoted=1)
    due = []
    panel.pending_ready.connect(lambda _p: due.append(not panel.operator_auto_launch_used))

    panel._complete_operator_pending(automatic=True)

    assert due == [False]


@pytest.mark.parametrize("automatic", [True, False])
def test_leaving_the_question_open_moves_nothing_and_stops_asking(
    panel, qtbot, tmp_path, automatic
):
    panel.calls.find.return_value = (_mismatch(tmp_path), _mismatch(tmp_path))
    _answer(panel, QDialog.Rejected, promoted=1)

    with qtbot.waitSignal(panel.pending_postponed):
        panel._complete_operator_pending(automatic=automatic)
    qtbot.wait(400)

    assert panel.calls.dialog.call_count == 1
    panel.calls.promote.assert_not_called()
    panel._launch_labelimg.assert_not_called()
    assert not panel.complete_pending_btn.isHidden()
    assert panel.complete_pending_btn.isEnabled()


def test_a_hidden_window_does_not_own_the_question(panel, tmp_path):
    panel.calls.find.return_value = (_mismatch(tmp_path),)
    _answer(panel, QDialog.Accepted, promoted=1)

    panel._complete_operator_pending(automatic=True)

    assert panel.calls.dialog.call_args.args[4] is None
