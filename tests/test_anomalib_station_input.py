"""Training must see the picture the station feeds anomalib, not the raw frame."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from picture_tool.train import anomalib_station_input, anomalib_trainer
from picture_tool.train.anomalib_station_input import STATION_INPUT_TRANSFORM

FIXTURE = Path(__file__).parent / "fixtures" / "anomalib_station_input" / "letterbox_contract.npz"


def test_the_copied_letterbox_matches_the_stations_output() -> None:
    """The fixture was produced by yolo11_inference's own ImageUtils.letterbox.

    It runs the station's exact steps (BGR->RGB, letterbox with black fill,
    RGB->BGR) on a 3:2 image. If either repo changes its letterbox, this fails.
    """
    data = np.load(FIXTURE)

    produced = anomalib_station_input.letterbox(data["image"], size=(32, 32), fill_color=(0, 0, 0))

    assert np.array_equal(produced, data["expected"])


def test_a_camera_frame_becomes_a_black_barred_640_square() -> None:
    frame = np.full((2048, 3072, 3), 200, dtype=np.uint8)

    converted = anomalib_station_input.to_station_input(frame)

    assert converted.shape == (640, 640, 3)
    # 2048 * 640/3072 = 426 rows of picture, centred; the rest is black.
    assert converted[:107].max() == 0 and converted[533:].max() == 0
    assert converted[107:533].min() == 200


def _write(path: Path, shape: tuple[int, ...] = (60, 90, 3), value: int = 120) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.full(shape, value, dtype=np.uint8))


def test_training_folders_are_converted_without_touching_the_source(tmp_path) -> None:
    source = tmp_path / "data" / "anomalib"
    _write(source / "train" / "good" / "a.png")
    _write(source / "test" / "bad" / "b.bmp")
    cfg = anomalib_trainer.parse_anomalib_training_config(
        {
            "anomalib_training": {
                "root": str(source),
                "normal_dir": "train/good",
                "abnormal_dir": "test/bad",
                "project": str(tmp_path / "runs"),
                "name": "Cable1_A",
            }
        }
    )

    converted = anomalib_trainer._with_station_input(cfg, anomalib_trainer.logging.getLogger("test"))

    assert converted.root == tmp_path / "runs" / "station_input" / "Cable1_A"
    good = converted.normal_dir / "a.jpg"
    bad = converted.abnormal_dir / "b.jpg"
    assert cv2.imread(str(good)).shape == (640, 640, 3)
    assert cv2.imread(str(bad)).shape == (640, 640, 3)
    assert (source / "train" / "good" / "a.png").is_file()  # source untouched


def _run_with_report(tmp_path: Path, *, station_input: dict | None, abnormal: int = 3) -> Path:
    run_dir = tmp_path / "run"
    (run_dir / "weights" / "lightning").mkdir(parents=True)
    (run_dir / "weights" / "lightning" / "model.ckpt").write_text("checkpoint", encoding="utf-8")
    (run_dir / "training_metadata.json").write_text(
        json.dumps({"station_input": station_input}), encoding="utf-8"
    )
    data = tmp_path / "data"
    for index in range(4):
        _write(data / "train" / "good" / f"{index}.png")
    for index in range(abnormal):
        _write(data / "test" / "bad" / f"{index}.png")
    cfg = {
        "anomalib_training": {
            "root": str(data),
            "normal_dir": "train/good",
            "abnormal_dir": "test/bad" if abnormal else None,
            "project": str(tmp_path / "runs"),
            "name": "Cable1_A",
        }
    }
    anomalib_trainer._write_folder_training_report(
        input_dir=data,
        product="Cable1",
        area="A",
        run_dir=run_dir,
        cfg=cfg,
        parsed_cfg=anomalib_trainer.parse_anomalib_training_config(cfg),
    )
    return run_dir


def test_a_run_trained_on_the_station_format_with_abnormal_images_is_usable(tmp_path) -> None:
    run_dir = _run_with_report(tmp_path, station_input=STATION_INPUT_TRANSFORM)

    report = json.loads((run_dir / "training_report.json").read_text(encoding="utf-8"))

    assert report["usable_for_deployment"] is True
    assert report["station_input"] == STATION_INPUT_TRANSFORM


def test_a_run_trained_on_raw_files_is_not_usable_even_with_abnormal_images(tmp_path) -> None:
    run_dir = _run_with_report(tmp_path, station_input=None)

    report = json.loads((run_dir / "training_report.json").read_text(encoding="utf-8"))

    assert report["usable_for_deployment"] is False
    assert any("station's input format" in warning for warning in report["warnings"])


def test_deploying_an_unusable_run_is_refused(tmp_path) -> None:
    run_dir = _run_with_report(tmp_path, station_input=None)

    with pytest.raises(anomalib_trainer.AnomalibDeploymentRefused, match="allow-unvalidated"):
        anomalib_trainer.deploy_anomalib_run(
            run_dir, inference_root=tmp_path / "inference", product="Cable1", area="A"
        )

    assert not (tmp_path / "inference" / "models" / "Cable1" / "A" / "anomalib" / "weights").exists()


def test_a_baseline_only_run_is_refused_too(tmp_path) -> None:
    """Spec LIF-09: the PCBA1/B baseline model was marked unusable and shipped anyway."""
    run_dir = _run_with_report(tmp_path, station_input=STATION_INPUT_TRANSFORM, abnormal=0)

    with pytest.raises(anomalib_trainer.AnomalibDeploymentRefused):
        anomalib_trainer.deploy_anomalib_run(
            run_dir, inference_root=tmp_path / "inference", product="Cable1", area="A"
        )


def test_the_yolo_split_is_not_taken_as_anomalib_training_data(tmp_path) -> None:
    product = tmp_path / "PCBA1" / "B"
    _write(product / "split" / "train" / "images" / "a.png")
    _write(product / "raw" / "b.png")

    with pytest.raises(ValueError, match="YOLO split is not used"):
        anomalib_trainer.infer_anomalib_folder_layout(product)


def test_a_flat_folder_of_good_frames_is_still_accepted(tmp_path) -> None:
    folder = tmp_path / "good_frames"
    _write(folder / "a.png")

    layout = anomalib_trainer.infer_anomalib_folder_layout(folder)

    assert layout["normal_dir"] == Path("good_frames")
