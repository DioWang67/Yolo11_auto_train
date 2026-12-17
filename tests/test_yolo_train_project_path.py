"""Where YOLO training writes its run, and whether everyone else looks there.

Since the 2026-10-19 stack upgrade (ultralytics 8.3.253), ``get_save_dir``
treats a *relative* project with more than one part ("runs/Cable1/A") as a
nested hub-style project and saves under ``RUNS_DIR/<task>/runs/Cable1/A``.
Path resolution gives every station exactly such a project, so training
wrote to ``runs/detect/runs/<product>/<area>/train`` while evaluation,
deploy and the retry lookup still searched ``runs/<product>/<area>/train*``.
For a new product that failed ("Could not detect any existing model
weights"); for Cable1/A, whose July runs are still there, evaluation would
have picked the 07-27 champion run and deployed it as the new retrain.
Found by a real new-model run in a sandbox on 2026-12-17.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from picture_tool.path_resolver import resolve_project_paths
from picture_tool.pipeline.artifacts import find_yolo_run_artifact
from picture_tool.train import yolo_trainer


def _station_config(tmp_path: Path) -> dict:
    return resolve_project_paths({"yolo_training": {"epochs": 1}}, "DemoPCB,A")


def test_the_trainer_hands_ultralytics_an_absolute_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _station_config(tmp_path)
    assert not Path(config["yolo_training"]["project"]).is_absolute()  # what the resolver gives

    params = yolo_trainer._parse_yolo_config(config)

    assert Path(params["project"]).is_absolute()
    assert Path(params["project"]) == (tmp_path / "runs" / "DemoPCB" / "A").resolve()


def test_ultralytics_saves_where_evaluation_looks(tmp_path, monkeypatch):
    cfg_module = pytest.importorskip("ultralytics.cfg")
    monkeypatch.chdir(tmp_path)
    config = _station_config(tmp_path)
    params = yolo_trainer._parse_yolo_config(config)

    save_dir = cfg_module.get_save_dir(
        SimpleNamespace(project=params["project"], name=params["name"], task="detect",
                        mode="train", exist_ok=True, save_dir=None)
    )
    weights = save_dir / "weights" / "best.pt"
    weights.parent.mkdir(parents=True)
    weights.write_bytes(b"trained just now")

    assert save_dir == (tmp_path / "runs" / "DemoPCB" / "A" / "train").resolve()
    found = find_yolo_run_artifact(config)
    assert found is not None and found.primary_artifact == weights.resolve()


def test_a_stale_run_is_not_what_evaluation_finds_after_training(tmp_path, monkeypatch):
    """The Cable1/A case: an old run sits where evaluation searches."""
    cfg_module = pytest.importorskip("ultralytics.cfg")
    monkeypatch.chdir(tmp_path)
    config = _station_config(tmp_path)
    stale = tmp_path / "runs" / "DemoPCB" / "A" / "train10" / "weights" / "best.pt"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"the July champion")
    params = yolo_trainer._parse_yolo_config(config)

    save_dir = cfg_module.get_save_dir(
        SimpleNamespace(project=params["project"], name=params["name"], task="detect",
                        mode="train", exist_ok=False, save_dir=None)
    )
    fresh = save_dir / "weights" / "best.pt"
    fresh.parent.mkdir(parents=True)
    fresh.write_bytes(b"trained just now")

    found = find_yolo_run_artifact(config)
    assert found is not None and found.primary_artifact == fresh.resolve()
