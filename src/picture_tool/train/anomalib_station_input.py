"""The picture the station's anomalib model actually sees, reproduced for training.

yolo11_inference never hands anomalib the camera frame. Its
``core/anomalib_inference_model.py::infer`` letterboxes the frame to 640x640
with black bars (``core/utils.py::ImageUtils.letterbox``, INTER_AREA), writes it
as a JPEG and lets anomalib read that file. A model trained on anything else
meets a different picture at the station. On 2026-12-02 a Cable1/A model trained
on raw 3072x2048 frames scored every replayed frame 1.0, and the PCBA1/B model,
trained on YOLO split images, scored every camera frame 1.0.

So training images go through the same steps first, and the deployed stamp
records which steps they were so the station can refuse a model trained on
something else. The two repos do not import each other: keep ``letterbox`` in
step with the inference repo (the test fixture pins its output).
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

#: Recorded in the training metadata and the deployed compatibility stamp.
STATION_INPUT_TRANSFORM: dict = {
    "kind": "letterbox_jpeg",
    "version": 1,
    "size": [640, 640],
    "fill": [0, 0, 0],
    "interpolation": "area",
    "encoding": "jpeg",
}

_IMAGE_SUFFIXES = {".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


class StationInputError(ValueError):
    """An image could not be put into the station's input format."""


def letterbox(
    img: np.ndarray,
    size: tuple[int, int] = (640, 640),
    fill_color: tuple[int, int, int] = (0, 0, 0),
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """Copy of yolo11_inference ``ImageUtils.letterbox``; ``size`` is (height, width).

    The station converts BGR to RGB before letterboxing and back after. Every
    step here acts on each channel alike and the fill is black, so applying it
    to the BGR image directly gives the same pixels.
    """
    h, w = img.shape[:2]
    target_h, target_w = size
    ratio = min(target_w / w, target_h / h)
    new_w, new_h = int(w * ratio), int(h * ratio)
    resized = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
    channels = img.shape[2] if img.ndim == 3 else None
    shape = (target_h, target_w, channels) if channels else (target_h, target_w)
    padded = np.full(shape, fill_color[: channels or 1] if channels else fill_color[0], dtype=img.dtype)
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    padded[top: top + new_h, left: left + new_w] = resized
    return padded


def to_station_input(image_bgr: np.ndarray) -> np.ndarray:
    size = tuple(STATION_INPUT_TRANSFORM["size"])
    fill = tuple(STATION_INPUT_TRANSFORM["fill"])
    return letterbox(image_bgr, size=size, fill_color=fill)  # type: ignore[arg-type]


def convert_tree(source: Path, destination: Path, *, masks: bool = False) -> int:
    """Write every image under ``source`` to ``destination`` in the station's format.

    Images become JPEG files (the station hands anomalib a JPEG). Masks keep
    their format and are resized with nearest-neighbour so labels stay binary.
    Returns the number of files written.
    """
    count = 0
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() not in _IMAGE_SUFFIXES or not path.is_file():
            continue
        flags = cv2.IMREAD_GRAYSCALE if masks else cv2.IMREAD_COLOR
        image = cv2.imread(str(path), flags)
        if image is None:
            raise StationInputError(f"Cannot read image for training: {path}")
        relative = path.relative_to(source)
        if masks:
            converted = letterbox(image, size=tuple(STATION_INPUT_TRANSFORM["size"]), fill_color=(0, 0, 0),
                                  interpolation=cv2.INTER_NEAREST)
            target = destination / relative
        else:
            converted = to_station_input(image)
            target = (destination / relative).with_suffix(".jpg")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), converted):
            raise StationInputError(f"Cannot write converted training image: {target}")
        count += 1
    return count
