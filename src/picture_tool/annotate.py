"""Open LabelImg on a folder of images, for a caller outside this project.

The inference GUI's 新模型 page has the images and the class names but not
LabelImg, which is vendored here and needs this project's Python. So it asks
the training launcher (``open_operator_training.bat --label <request.json>``),
which runs this module in the right environment.

The request is a JSON file rather than arguments: class names may be Chinese
or contain spaces, and a batch file's quoting is not a safe place to carry
them. Shape::

    {"images": "<dir>", "labels": "<dir>", "classes": ["Red", "Green"]}

Blocks until LabelImg closes, so the caller can tell labelling has ended by
the process ending. Exit codes: 0 LabelImg closed normally, 2 bad request,
3 LabelImg missing, 4 could not start, otherwise LabelImg's own exit code.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from picture_tool.gui.labelimg_launcher import LabelImgLauncher

EXIT_BAD_REQUEST = 2
EXIT_NOT_INSTALLED = 3
EXIT_LAUNCH_FAILED = 4


class AnnotationRequestError(ValueError):
    """The request file is missing, unreadable or incomplete."""


def read_request(path: str | Path) -> tuple[Path, Path, list[str]]:
    """``(images, labels, classes)`` from a request file, validated."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AnnotationRequestError(f"Unable to read annotation request: {exc}") from exc
    if not isinstance(payload, dict):
        raise AnnotationRequestError("Annotation request must be a JSON object.")
    images = Path(str(payload.get("images") or "")).expanduser()
    labels = Path(str(payload.get("labels") or "")).expanduser()
    classes = payload.get("classes")
    if not str(payload.get("images") or "").strip() or not images.is_dir():
        raise AnnotationRequestError(f"Image folder not found: {images}")
    if not str(payload.get("labels") or "").strip():
        raise AnnotationRequestError("Label folder is missing from the request.")
    if not isinstance(classes, list) or not classes:
        raise AnnotationRequestError("Annotation request needs its class names.")
    return images.resolve(), labels.resolve(), [str(name) for name in classes]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("Usage: python -m picture_tool.annotate <request.json>", file=sys.stderr)
        return EXIT_BAD_REQUEST
    try:
        images, labels, classes = read_request(args[0])
    except AnnotationRequestError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return EXIT_BAD_REQUEST
    launcher = LabelImgLauncher()
    if not launcher.is_installed():
        print("ERROR: LabelImg is not available in this environment.", file=sys.stderr)
        return EXIT_NOT_INSTALLED
    if not launcher.prepare_environment(classes, images, labels):
        print("ERROR: Unable to prepare the LabelImg class files.", file=sys.stderr)
        return EXIT_BAD_REQUEST
    if not launcher.launch(images, labels, labels.parent / "predefined_classes.txt"):
        print(f"ERROR: {launcher.last_error}", file=sys.stderr)
        return EXIT_LAUNCH_FAILED
    code = launcher.wait_for_completion()
    if code != 0:
        # LabelImg's own output goes to its launch log, so without this the
        # caller saw only the runtime check's last line and not why it died.
        # The log tail ends with the exception, which is what a caller shows.
        print(f"ERROR: {launcher.process_exit_error() or f'LabelImg exited with code {code}'}", file=sys.stderr)
    return code


if __name__ == "__main__":  # pragma: no cover - exercised through the launcher
    raise SystemExit(main())
