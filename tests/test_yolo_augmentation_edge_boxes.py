"""YOLO augmentation and label boxes that sit on the image edge.

Labels carry six decimals, so a box drawn flush with an edge can land a
hair outside the image: ``cx 0.045312, w 0.090625`` puts ``x_min`` at
-5e-7. albumentations refuses anything outside [0, 1], and before the fix
that one label failed the whole augmentation step, and with it the
training run (autotrain sandbox, 2026-12-16, african-wildlife).

These tests go through ``run_yolo_augmentation`` with the shipped
operations, the same entry point the operator and autotrain pipelines call.
"""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from picture_tool.augment import yolo_data_augmentor
from picture_tool.augment.yolo_data_augmentor import (
    EDGE_ROUNDING_TOLERANCE,
    AugmentationError,
    clip_edge_rounding,
)
from picture_tool.tasks.augmentation import run_yolo_augmentation

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def real_albumentations(monkeypatch):
    """The module skips importing albumentations under PYTEST_IS_RUNNING.

    The failure lives in albumentations' own bbox check, so these tests need
    the real library (pinned in requirements-dev, which CI's test job installs).
    """
    library = pytest.importorskip("albumentations")
    monkeypatch.setattr(yolo_data_augmentor, "A", library)
    return library

# Real labels: the first failed the autotrain cycle; the second is one of the
# three bottom-edge boxes in the station's golden v1.
LEFT_EDGE_ROUNDING = "3 0.045312 0.559459 0.090625 0.229730"
BOTTOM_EDGE_ROUNDING = "1 0.260270 0.972294 0.043985 0.055413"
INSIDE = "0 0.500000 0.500000 0.200000 0.200000"


def _config(tmp_path: Path, num_images: int = 2) -> dict:
    shipped = yaml.safe_load(
        (REPO_ROOT / "configs" / "default_pipeline.yaml").read_text(encoding="utf-8")
    )
    section = copy.deepcopy(shipped["yolo_augmentation"])
    section["input"] = {
        "image_dir": str(tmp_path / "raw" / "images"),
        "label_dir": str(tmp_path / "raw" / "labels"),
    }
    section["output"] = {
        "image_dir": str(tmp_path / "processed" / "images"),
        "label_dir": str(tmp_path / "processed" / "labels"),
        "debug_dir": str(tmp_path / "debug"),
    }
    section["processing"] = {"num_workers": 1}
    section["augmentation"]["num_images"] = num_images
    return {"yolo_augmentation": section}


def _write_pair(tmp_path: Path, name: str, label_lines: list[str]) -> None:
    images = tmp_path / "raw" / "images"
    labels = tmp_path / "raw" / "labels"
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    assert cv2.imwrite(str(images / f"{name}.png"), image)
    (labels / f"{name}.txt").write_text("\n".join(label_lines) + "\n", encoding="utf-8")


def _box_extents(line: str) -> tuple[float, float, float, float]:
    _, cx, cy, w, h = map(float, line.split())
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def test_rounding_past_the_edge_no_longer_fails_augmentation(
    tmp_path, monkeypatch, real_albumentations
):
    monkeypatch.chdir(tmp_path)  # the augmentor writes its log file in the CWD
    _write_pair(tmp_path, "edge", [INSIDE, LEFT_EDGE_ROUNDING, BOTTOM_EDGE_ROUNDING])

    run_yolo_augmentation(_config(tmp_path), None)

    outputs = sorted((tmp_path / "processed" / "labels").glob("edge_aug_*.txt"))
    assert [path.name for path in outputs] == ["edge_aug_1.txt", "edge_aug_2.txt"]
    for path in outputs:
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines, f"{path.name} lost every box"
        for line in lines:
            x_min, y_min, x_max, y_max = _box_extents(line)
            # Output keeps six decimals, so allow that rounding and no more.
            assert -1e-6 <= x_min and -1e-6 <= y_min
            assert x_max <= 1 + 1e-6 and y_max <= 1 + 1e-6


def test_a_box_that_really_runs_off_the_image_still_stops_with_file_and_line(
    tmp_path, monkeypatch, real_albumentations
):
    monkeypatch.chdir(tmp_path)
    # x_min = 0.02 - 0.05 = -0.03: 19 px at 640, a labelling error, not rounding.
    _write_pair(tmp_path, "off", [INSIDE, "2 0.020000 0.500000 0.100000 0.200000"])

    with pytest.raises(AugmentationError) as caught:
        run_yolo_augmentation(_config(tmp_path), None)

    message = str(caught.value)
    assert "off.txt" in message
    assert "line 2" in message


def test_clip_leaves_boxes_inside_the_image_untouched():
    box = [0.3, 0.4, 0.2, 0.1]
    assert clip_edge_rounding(box) == box


def test_clip_pulls_rounding_back_to_the_edge():
    x_center, y_center, width, height = clip_edge_rounding(
        [0.045312, 0.559459, 0.090625, 0.229730]
    )
    assert x_center - width / 2 == pytest.approx(0.0, abs=1e-12)
    assert x_center - width / 2 >= 0
    assert x_center + width / 2 == pytest.approx(0.0906245, abs=1e-12)
    # Only the axis that overflowed is re-derived.
    assert (y_center, height) == (0.559459, 0.229730)


def test_clip_refuses_overflow_beyond_the_tolerance():
    just_over = 1.5 * EDGE_ROUNDING_TOLERANCE
    with pytest.raises(ValueError, match="past the image edge"):
        clip_edge_rounding([0.05 - just_over, 0.5, 0.1, 0.2])
