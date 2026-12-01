"""``python -m picture_tool.annotate``: LabelImg for the inference GUI's new-model page."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import picture_tool.annotate as annotate


def _request(tmp_path: Path, **overrides) -> Path:
    images = tmp_path / "raw" / "images"
    images.mkdir(parents=True, exist_ok=True)
    payload = {"images": str(images), "labels": str(tmp_path / "raw" / "labels"), "classes": ["紅線", "Green"]}
    payload.update(overrides)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


class FakeLauncher:
    instances: list[FakeLauncher] = []
    installed = True
    launches = True
    exit_code = 0

    def __init__(self) -> None:
        self.prepared = None
        self.launched = None
        self.last_error = "could not start"
        FakeLauncher.instances.append(self)

    def is_installed(self) -> bool:
        return FakeLauncher.installed

    def prepare_environment(self, classes, images, labels) -> bool:
        self.prepared = (classes, images, labels)
        return True

    def launch(self, images, labels, classes_file) -> bool:
        self.launched = (images, labels, classes_file)
        return FakeLauncher.launches

    def wait_for_completion(self) -> int:
        return FakeLauncher.exit_code

    def process_exit_error(self):
        return "LabelImg exited with code 1.\nTraceback...\nModuleNotFoundError: No module named 'lxml'"


@pytest.fixture(autouse=True)
def fake_launcher(monkeypatch):
    FakeLauncher.instances = []
    FakeLauncher.installed = True
    FakeLauncher.launches = True
    FakeLauncher.exit_code = 0
    monkeypatch.setattr(annotate, "LabelImgLauncher", FakeLauncher)


def test_class_names_travel_intact_through_the_request_file(tmp_path):
    """Chinese and spaced names are why this is a file, not batch arguments."""
    request = _request(tmp_path)

    assert annotate.main([str(request)]) == 0

    classes, images, labels = FakeLauncher.instances[0].prepared
    assert classes == ["紅線", "Green"]
    assert images == (tmp_path / "raw" / "images").resolve()
    assert labels == (tmp_path / "raw" / "labels").resolve()
    assert FakeLauncher.instances[0].launched[2] == labels.parent / "predefined_classes.txt"


@pytest.mark.parametrize(
    "overrides",
    [{"classes": []}, {"classes": "Red"}, {"images": ""}, {"labels": ""}],
)
def test_an_incomplete_request_is_refused_without_opening_anything(tmp_path, overrides):
    request = _request(tmp_path, **overrides)

    assert annotate.main([str(request)]) == annotate.EXIT_BAD_REQUEST
    assert all(launcher.launched is None for launcher in FakeLauncher.instances)


def test_an_unreadable_request_is_refused(tmp_path):
    assert annotate.main([str(tmp_path / "missing.json")]) == annotate.EXIT_BAD_REQUEST


def test_a_missing_labelimg_says_so(tmp_path):
    FakeLauncher.installed = False

    assert annotate.main([str(_request(tmp_path))]) == annotate.EXIT_NOT_INSTALLED


def test_a_failed_launch_says_so(tmp_path, capsys):
    FakeLauncher.launches = False

    assert annotate.main([str(_request(tmp_path))]) == annotate.EXIT_LAUNCH_FAILED
    assert "could not start" in capsys.readouterr().err


def test_usage_without_a_request(capsys):
    assert annotate.main([]) == annotate.EXIT_BAD_REQUEST
    assert "Usage" in capsys.readouterr().err


def test_the_launcher_passes_the_annotation_exit_code_through():
    """Regression: inside a ( ) block %ERRORLEVEL% expands before the module runs.

    The branch first returned 0 for every outcome, so the 新模型 page could not
    tell a LabelImg that never opened from one the engineer closed. It now runs
    from a label outside any block.
    """
    script = (Path(__file__).resolve().parents[1] / "open_operator_training.bat").read_text(encoding="utf-8")
    label = script[script.index("\n:label") :]

    assert 'if /I "%~1"=="--label" goto :label' in script
    assert "picture_tool.annotate" in label
    assert label.rstrip().endswith("exit /b %ERRORLEVEL%")


def test_a_labelimg_that_dies_reports_why_on_its_last_line(tmp_path, capsys):
    """The 新模型 page shows the last line; it must be the cause, not a version check."""
    FakeLauncher.exit_code = 1

    assert annotate.main([str(_request(tmp_path))]) == 1
    assert capsys.readouterr().err.strip().splitlines()[-1] == "ModuleNotFoundError: No module named 'lxml'"
