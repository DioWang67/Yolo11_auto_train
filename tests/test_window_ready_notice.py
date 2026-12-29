"""The inspection GUI opens this tool and waits for one line to know it is up."""

import sys

import pytest

from picture_tool.gui import app as gui_app


class _Font:
    def __init__(self, *_args) -> None:
        pass

    def setFamilies(self, _families) -> None:  # noqa: N802 - Qt API name
        pass

    def setPointSize(self, _size) -> None:  # noqa: N802 - Qt API name
        pass


class _Application:
    pending: list = []

    def __init__(self, _arguments) -> None:
        pass

    def setFont(self, _font) -> None:  # noqa: N802 - Qt API name
        pass

    def setQuitOnLastWindowClosed(self, _enabled) -> None:  # noqa: N802 - Qt API name
        pass

    def exec_(self) -> int:
        for callback in self.pending:
            callback()
        return 0


class _Window:
    shown = False

    def set_background_mode(self, _enabled) -> None:
        pass

    def show(self) -> None:
        self.shown = True

    def winId(self) -> int:  # noqa: N802 - Qt API name
        assert self.shown
        return 4242

    def apply_operator_handoff(self, _path) -> None:
        pass


@pytest.fixture
def start(monkeypatch, tmp_path):
    handoff = tmp_path / "handoff.json"
    handoff.write_text("{}", encoding="utf-8")
    pending = []

    monkeypatch.setattr(_Application, "pending", pending)
    monkeypatch.setattr(gui_app, "QApplication", _Application)
    monkeypatch.setattr(gui_app, "MainWindow", _Window)
    monkeypatch.setattr(gui_app.QtGui, "QFont", _Font)
    monkeypatch.setattr(
        gui_app.QTimer, "singleShot", lambda _delay, callback: pending.append(callback)
    )

    def run(*arguments):
        arguments = [str(handoff) if a == "HANDOFF" else a for a in arguments]
        monkeypatch.setattr(sys, "argv", ["picture-tool", *arguments])
        with pytest.raises(SystemExit) as stopped:
            gui_app.main()
        assert stopped.value.code == 0

    return run


def test_a_visible_window_is_reported_once_it_is_up(start, capsys):
    start()

    assert capsys.readouterr().out == "WINDOW_READY 4242\n"


def test_a_background_worker_reports_no_window(start, capsys):
    start("--handoff", "HANDOFF", "--background")

    assert "WINDOW_READY" not in capsys.readouterr().out


def test_a_closed_pipe_does_not_stop_the_tool(start, monkeypatch):
    """The inspection GUI may have been closed while this one was loading."""

    class Closed:
        def write(self, _text):
            raise OSError(22, "Invalid argument")

        flush = write

    monkeypatch.setattr(sys, "stdout", Closed())
    start()
