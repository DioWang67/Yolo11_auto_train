"""Validate pending YOLO annotations and promote them into the raw dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
import os
import shutil
import time
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Iterator

from picture_tool.dataset_manifest_lock import (
    DatasetManifestLockTimeoutError,
    dataset_manifest_lock,
    master_manifest_lock,
)
from picture_tool.operator_job import OperatorJobError, update_job_status


logger = logging.getLogger(__name__)

READY_FIELDS = [
    "source_manifest",
    "review_label",
    "review_note",
    "source_image",
    "output_image",
    "output_label",
    "annotation_status",
    "sample_id",
    "image_sha256",
    "product",
    "area",
    "timestamp",
    "status",
    "decision_reasons",
    "model_version",
    "class_names_json",
    "class_map_json",
    "class_schema_hash",
]

PENDING_FIELDS = [
    "sample_id",
    "image_sha256",
    "product",
    "area",
    "timestamp",
    "review_label",
    "reason",
    "annotation_status",
    "review_note",
    "status",
    "decision_reasons",
    "model_version",
    "class_names_json",
    "class_map_json",
    "class_schema_hash",
    "detections_json",
    "source_image",
    "detection_source_image",
    "output_image",
    "output_label",
    "label_baseline_sha256",
    "config_snapshot_path",
    "expected_class_counts_json",
]

MISSING_LABEL_BASELINE = "missing"
VERIFICATION_RECEIPT_SCHEMA_VERSION = 1
# The case was confirmed as shown; only the number of its boxes is in question.
LABEL_COUNT_REASON = "label_counts_differ_from_product"
# LabelImg only saves an image whose boxes were touched.
UNCHANGED_DRAFT_DETAIL = "框還沒有改過；框本來就對時，也要動一下再按 Ctrl+S"
CORRECTION_REASONS = {
    "false_detection_requires_correction",
    "box_geometry_requires_correction",
    "wrong_class_requires_correction",
    "operator_uncertain_requires_review",
    LABEL_COUNT_REASON,
}
# Decisions to keep a label whose boxes differ from the product, one per line,
# beside the handoff. The entries name the label content they were made for.
COUNT_CONFIRMATION_LOG = "label_count_confirmations.jsonl"
# Samples whose boxes a person changed, one per line, beside the handoff.
CORRECTION_LOG = "label_corrections.jsonl"
SYNCED_LABELS_FILE = ".synced.json"
YOLO_IMAGE_SUFFIXES = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)

# LabelImg only ever shows the file name, so the correction the operator has to
# perform travels in that name. The leading digit keeps identical work grouped
# together when the file list is sorted, which removes the constant task
# switching of guessing each image's defect.
ANNOTATION_TASK_PREFIXES = {
    "missed_detection_requires_box_annotation": "1-補框",
    "false_detection_requires_correction": "2-刪錯框",
    "wrong_class_requires_correction": "3-改類別",
    "box_geometry_requires_correction": "4-調整框",
    "operator_uncertain_requires_review": "5-待確認",
    LABEL_COUNT_REASON: "6-核對框數",
}
DEFAULT_ANNOTATION_TASK_PREFIX = "9-確認"


class PendingAnnotationError(ValueError):
    """Raised when pending annotation data is unsafe to promote."""


@dataclass(frozen=True)
class PendingPromotionReport:
    """Result of validating and promoting completed pending annotations."""

    promoted_count: int
    remaining_count: int
    total_ready_count: int
    handoff_path: Path


@dataclass(frozen=True)
class PendingProgressItem:
    """One job-owned image that is not yet safe to promote."""

    image_name: str
    status: str
    detail: str = ""


@dataclass(frozen=True)
class PendingAnnotationProgress:
    """Promotion-aware progress for the current immutable operator job."""

    total_count: int
    completed_count: int
    pending_items: tuple[PendingProgressItem, ...]
    #: Images of a product whose part counts are unknown, so nothing was compared.
    unchecked_count: int = 0


@dataclass(frozen=True)
class LabelCountMismatch:
    """One saved label with other boxes than the product has parts."""

    sample_id: str
    image_path: Path
    label_path: Path
    label_text: str
    label_sha256: str
    missing: dict[str, int]
    extra: dict[str, int]

    @property
    def summary(self) -> str:
        """Say what differs, in the class names the annotation tool shows."""
        return _describe_count_difference(self.missing, self.extra)


@dataclass(frozen=True)
class _PendingLabelInspection:
    status: str
    label_text: str = ""
    detail: str = ""
    missing: dict[str, int] | None = None
    extra: dict[str, int] | None = None


@dataclass(frozen=True)
class _JobRow:
    """One pending row of the current job with its files and its state."""

    row: dict[str, str]
    sample_id: str
    image_path: Path | None
    label_path: Path | None
    inspection: _PendingLabelInspection


@dataclass(frozen=True)
class _PlannedPromotion:
    """One fully validated pending row, resolved before any file is moved."""

    sample_id: str
    pending_image: Path
    pending_label: Path
    output_image: Path
    output_label: Path
    label_text: str
    ready_row: dict[str, str]
    boxes_changed: bool


def configure_pending_workspace(
    dataset_root: str | Path, class_names: list[str]
) -> tuple[Path, Path, Path]:
    """Prepare LabelImg input/output paths and its ordered class file.

    Args:
        dataset_root: Product/station dataset root.
        class_names: Ordered YOLO class names.

    Returns:
        ``(images_dir, labels_dir, predefined_classes_file)``.

    Raises:
        PendingAnnotationError: If the class contract is empty.
    """
    if not class_names or any(not str(name).strip() for name in class_names):
        raise PendingAnnotationError("The annotation class list is empty or invalid.")
    root = Path(dataset_root).expanduser().resolve()
    pending_root = root / "review_pending"
    images_dir = pending_root / "images"
    labels_dir = pending_root / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    classes_file = pending_root / "predefined_classes.txt"
    class_text = "\n".join(class_names) + "\n"
    _write_text_atomic(classes_file, class_text)
    # Vendored LabelImg's YoloReader resolves classes.txt relative to each
    # annotation file, independently of the predefined-class CLI argument.
    _write_text_atomic(labels_dir / "classes.txt", class_text)
    return images_dir, labels_dir, classes_file


def configure_pending_job_workspace(
    dataset_root: str | Path,
    class_names: list[str],
    handoff_path: str | Path,
) -> tuple[Path, Path, Path]:
    """Prepare a LabelImg input directory scoped to one schema-v3 job.

    Legacy or not-yet-created handoffs retain the shared pending directory for
    backward compatibility.  Schema-v3 jobs receive copies of only their
    currently pending images, preventing historical queues from appearing in
    the same LabelImg session.

    They also receive a label folder of their own. LabelImg pairs a label with
    its image by file name, and the job's images are named after the required
    correction, so in the shared folder it would neither show the draft nor
    save where promotion reads. :func:`reconcile_pending_label_sidecars` brings
    saved labels back under the managed name.
    """
    root = Path(dataset_root).expanduser().resolve()
    shared_images, labels_dir, classes_file = configure_pending_workspace(
        root, class_names
    )
    handoff = Path(handoff_path).expanduser().resolve()
    if not handoff.is_file():
        return shared_images, labels_dir, classes_file
    scope = _handoff_pending_scope(handoff, root)
    if scope is None:
        return shared_images, labels_dir, classes_file

    data_root = root.parents[1]
    operator_root = (data_root / ".operator_handoff").resolve()
    if not handoff.is_relative_to(operator_root):
        raise PendingAnnotationError(
            f"Schema-v3 handoff is outside the operator job directory: {handoff}"
        )
    pending_manifest = root / "review_pending" / "manifest.csv"
    pending_rows = _read_csv(pending_manifest)
    desired_sources: dict[str, Path] = {}
    drafts: dict[str, Path | None] = {}
    for row in pending_rows:
        sample_id = str(row.get("sample_id") or row.get("image_sha256") or "")
        if sample_id not in scope:
            continue
        source = _managed_path(
            row.get("output_image"), shared_images, field_name="output_image"
        )
        if source is not None and source.is_file():
            name = workspace_image_name(row, source)
            desired_sources[name] = source
            drafts[f"{Path(name).stem}.txt"] = _pending_label_path(
                row, source, labels_dir
            )

    workspace = handoff.parent / "annotation_images"
    tool_labels = handoff.parent / "annotation_labels"
    workspace.mkdir(parents=True, exist_ok=True)
    with _target_lock(root):
        for candidate in workspace.iterdir():
            if (
                candidate.is_file()
                and candidate.suffix.lower() in YOLO_IMAGE_SUFFIXES
                and candidate.name not in desired_sources
            ):
                candidate.unlink()
        for filename, source in desired_sources.items():
            destination = workspace / filename
            if not destination.is_file() or _sha256_file(
                destination
            ) != _sha256_file(source):
                _copy_atomic(source, destination)
        _prepare_tool_labels(tool_labels, class_names, drafts)
    return workspace, tool_labels, classes_file


def _prepare_tool_labels(
    tool_labels: Path, class_names: list[str], drafts: dict[str, Path | None]
) -> None:
    """Give each job image its current label, keeping what the operator saved.

    Args:
        tool_labels: Folder LabelImg opens and saves labels in.
        class_names: Ordered YOLO class names.
        drafts: Managed label path by the label name LabelImg uses.
    """
    tool_labels.mkdir(parents=True, exist_ok=True)
    _write_text_atomic(tool_labels / "classes.txt", "\n".join(class_names) + "\n")
    synced = _read_synced_labels(tool_labels)
    for leftover in tool_labels.glob("*.txt"):
        if leftover.name != "classes.txt" and leftover.name not in drafts:
            leftover.unlink()
            _verification_receipt_path(leftover).unlink(missing_ok=True)
            synced.pop(_sync_key(leftover), None)
    for name, managed in drafts.items():
        label = tool_labels / name
        if (
            managed is not None
            and managed.is_file()
            and not _saved_in_tool(label, managed, synced)
        ):
            _copy_to_tool(managed, label, synced)
    _write_synced_labels(tool_labels, synced)


def _copy_to_tool(managed: Path, label: Path, synced: dict[str, str]) -> None:
    """Show the managed label in LabelImg and remember that nobody saved it."""
    digest = _sha256_file(managed)
    if not label.is_file() or _sha256_file(label) != digest:
        _copy_atomic(managed, label)
    _verification_receipt_path(label).unlink(missing_ok=True)
    synced[_sync_key(label)] = digest


def _saved_in_tool(label: Path, managed: Path, synced: dict[str, str]) -> bool:
    """Return whether somebody saved this label, rather than only opening it.

    Without a receipt, content that is neither what was last put there nor what
    is managed now was saved too: the training window ended before it could
    write the receipt.
    """
    if not label.is_file():
        return False
    if _has_matching_verification_receipt(label) or not managed.is_file():
        return True
    return _sha256_file(label) not in {synced.get(_sync_key(label)), _sha256_file(managed)}


def _sync_key(label: Path) -> str:
    return f"{label.parent.name}/{label.name}"


def _read_synced_labels(tool_labels: Path) -> dict[str, str]:
    """Return the label contents this job already exchanged with the queue.

    A damaged record only costs the memory of which labels were seen before, so
    it must not stop the job.
    """
    path = tool_labels / SYNCED_LABELS_FILE
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return {str(name): str(digest) for name, digest in payload["labels"].items()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        logger.warning("Ignoring the unreadable label sync record %s: %s", path, exc)
        return {}


def _write_synced_labels(tool_labels: Path, synced: dict[str, str]) -> None:
    _write_json_atomic(
        tool_labels / SYNCED_LABELS_FILE,
        {"schema_version": 1, "labels": dict(sorted(synced.items()))},
    )


def workspace_image_name(row: dict[str, str], source: Path) -> str:
    """Return the LabelImg file name that states this image's correction.

    The name is the only place LabelImg can carry the required action, so both
    the workspace builder and the sidecar reconciler derive it here to stay in
    sync. The sample identity is preserved so the file remains traceable.
    """
    prefix = ANNOTATION_TASK_PREFIXES.get(
        str(row.get("reason") or "").strip().lower(),
        DEFAULT_ANNOTATION_TASK_PREFIX,
    )
    return f"{prefix}-{source.name}"


def reconcile_pending_label_sidecars(
    dataset_root: str | Path,
    class_names: list[str],
    handoff_path: str | Path,
) -> int:
    """Import the labels saved in LabelImg under the names promotion reads.

    They come from the job's own label folder. Some LabelImg builds ignore
    their configured output directory and create a YOLO ``.txt`` beside the
    input image; those are taken as well.  Only labels owned by the current
    handoff are accepted.  Every candidate is validated before any destination
    is changed, then copied atomically into ``review_pending/labels`` with an
    explicit verification receipt.  Source sidecars remain as audit evidence.

    Of several saved labels for one image the latest wins, also over a label
    another job saved later. A label is imported once: a draft that was only
    opened, or a file imported before, never replaces newer work.

    Returns:
        Number of job-owned sidecars reconciled into the managed label folder.
    """
    if not class_names or any(not str(name).strip() for name in class_names):
        raise PendingAnnotationError("The annotation class list is empty or invalid.")
    root = Path(dataset_root).expanduser().resolve()
    handoff = Path(handoff_path).expanduser().resolve()
    workspace, tool_labels, _classes_file = configure_pending_job_workspace(
        root, class_names, handoff
    )
    workspace = workspace.resolve()
    tool_labels = tool_labels.resolve()
    labels_dir = (root / "review_pending" / "labels").resolve()
    pending_manifest = root / "review_pending" / "manifest.csv"
    rows = _read_csv(pending_manifest)
    scope = _handoff_pending_scope(handoff, root) if handoff.is_file() else None
    shared_images = (root / "review_pending" / "images").resolve()
    has_tool_labels = tool_labels != labels_dir

    with _target_lock(root):
        synced = _read_synced_labels(tool_labels) if has_tool_labels else {}
        reconciliations: list[tuple[Path, str, Path]] = []
        seen: dict[str, str] = {}
        shown: list[tuple[Path, Path]] = []
        for row in rows:
            sample_id = str(row.get("sample_id") or row.get("image_sha256") or "")
            if scope is not None and sample_id not in scope:
                continue
            image_path = _managed_path(
                row.get("output_image"), shared_images, field_name="output_image"
            )
            if image_path is None:
                continue
            destination = _pending_label_path(row, image_path, labels_dir)
            if destination is None:
                raise PendingAnnotationError(
                    f"Pending label destination is invalid for {image_path.name}."
                )
            label_name = f"{Path(workspace_image_name(row, image_path)).stem}.txt"
            # Accept the legacy un-prefixed name too, so a job that was already
            # open when this naming changed does not lose saved work.
            saved = _labels_not_yet_seen(
                (workspace / label_name, workspace / f"{image_path.stem}.txt"), synced
            )
            tool_label = tool_labels / label_name
            if has_tool_labels and _saved_in_tool(tool_label, destination, synced):
                saved[tool_label] = _sha256_file(tool_label)
            if not saved:
                continue
            seen.update({_sync_key(path): digest for path, digest in saved.items()})
            shown.append((destination, tool_label))
            sidecar = max(saved, key=lambda path: path.stat().st_mtime_ns)
            if _holds_a_later_save(destination, sidecar):
                continue
            if sidecar.resolve().parent not in {workspace, tool_labels}:
                raise PendingAnnotationError(
                    f"Unsafe LabelImg sidecar path: {sidecar.resolve()}"
                )
            label_text = _read_saved_label(sidecar, row, image_path, class_names)
            reconciliations.append((destination, label_text, sidecar))

        for destination, label_text, sidecar in reconciliations:
            _import_saved_label(sidecar, label_text, destination)
        if has_tool_labels:
            synced.update(seen)
            for destination, tool_label in shown:
                _copy_to_tool(destination, tool_label, synced)
            _write_synced_labels(tool_labels, synced)
        return len(reconciliations)


def _labels_not_yet_seen(
    candidates: tuple[Path, ...], synced: dict[str, str]
) -> dict[Path, str]:
    """Return the existing labels with their content hash, without the known ones."""
    digests = {path: _sha256_file(path) for path in candidates if path.is_file()}
    return {
        path: digest
        for path, digest in digests.items()
        if digest != synced.get(_sync_key(path))
    }


def _holds_a_later_save(managed: Path, sidecar: Path) -> bool:
    """Return whether the queue already has a label somebody saved after this one."""
    return (
        managed.is_file()
        and managed.stat().st_mtime_ns > sidecar.stat().st_mtime_ns
        and _has_matching_verification_receipt(managed)
    )


def _import_saved_label(sidecar: Path, label_text: str, managed: Path) -> None:
    """Take over one saved label together with the proof that it was saved."""
    saved_at = sidecar.stat().st_mtime_ns
    _write_text_atomic(managed, label_text)
    # Keep the time it was saved, so another job can tell which label is newer.
    os.utime(managed, ns=(saved_at, saved_at))
    record_label_verification(managed, managed.parent)


def _read_saved_label(
    sidecar: Path, row: dict[str, str], image_path: Path, class_names: list[str]
) -> str:
    """Return one saved label, refusing content that must not enter the queue."""
    label_text = sidecar.read_text(encoding="utf-8")
    errors = validate_yolo_label_text(label_text, len(class_names))
    if errors:
        raise PendingAnnotationError(
            f"Invalid annotation {sidecar.name}: " + "; ".join(errors[:5])
        )
    review_label = str(row.get("review_label") or "").strip().lower()
    reason = str(row.get("reason") or "").strip().lower()
    if not label_text.strip() and (
        review_label == "false_negative"
        or reason == "missed_detection_requires_box_annotation"
    ):
        raise PendingAnnotationError(
            f"漏檢影像 {image_path.name} 尚未框出目標。"
            "請在標註工具至少畫一個正確框並儲存。"
        )
    return label_text


def inspect_pending_annotation_progress(
    dataset_root: str | Path,
    class_names: list[str],
    handoff_path: str | Path,
) -> PendingAnnotationProgress:
    """Return progress using the same safety rules as pending promotion."""
    if not class_names or any(not str(name).strip() for name in class_names):
        raise PendingAnnotationError("The annotation class list is empty or invalid.")
    job_rows = _inspect_job_rows(
        Path(dataset_root).expanduser().resolve(),
        class_names,
        Path(handoff_path).expanduser().resolve(),
    )
    pending_items = [
        PendingProgressItem(
            item.image_path.name
            if item.image_path is not None
            else f"review_{item.sample_id}.jpg",
            item.inspection.status,
            item.inspection.detail,
        )
        for item in job_rows
        if item.inspection.status != "complete"
    ]
    return PendingAnnotationProgress(
        total_count=len(job_rows),
        completed_count=len(job_rows) - len(pending_items),
        pending_items=tuple(sorted(pending_items, key=lambda item: item.image_name)),
        unchecked_count=sum(not _expected_counts(item.row) for item in job_rows),
    )


def _inspect_job_rows(
    root: Path, class_names: list[str], handoff: Path
) -> list[_JobRow]:
    """Classify every pending image that belongs to the current job."""
    images_dir = root / "review_pending" / "images"
    labels_dir = root / "review_pending" / "labels"
    scope = _handoff_pending_scope(handoff, root) if handoff.is_file() else None
    confirmed = _confirmed_label_counts(handoff)
    job_rows: list[_JobRow] = []
    for row in _read_csv(root / "review_pending" / "manifest.csv"):
        sample_id = str(row.get("sample_id") or row.get("image_sha256") or "")
        if scope is not None and sample_id not in scope:
            continue
        image_path = _managed_path(
            row.get("output_image"), images_dir, field_name="output_image"
        )
        label_path = None
        if image_path is None or not image_path.is_file():
            inspection = _PendingLabelInspection(
                "missing_image", detail="找不到待標註圖片"
            )
        else:
            label_path = _pending_label_path(row, image_path, labels_dir)
            inspection = _inspect_pending_label(
                row, label_path, class_names, confirmed
            )
        job_rows.append(_JobRow(row, sample_id, image_path, label_path, inspection))
    return job_rows


def find_label_count_mismatches(
    dataset_root: str | Path,
    class_names: list[str],
    handoff_path: str | Path,
) -> tuple[LabelCountMismatch, ...]:
    """Return the job's saved labels that need a decision before promotion.

    Labels saved beside the image are imported first, because promotion will do
    the same and must not meet a difference nobody was asked about.
    """
    root = Path(dataset_root).expanduser().resolve()
    handoff = Path(handoff_path).expanduser().resolve()
    reconcile_pending_label_sidecars(root, class_names, handoff)
    return tuple(
        LabelCountMismatch(
            sample_id=item.sample_id,
            image_path=item.image_path,
            label_path=item.label_path,
            label_text=item.inspection.label_text,
            label_sha256=_sha256_file(item.label_path),
            missing=item.inspection.missing or {},
            extra=item.inspection.extra or {},
        )
        for item in _inspect_job_rows(root, class_names, handoff)
        if item.inspection.status == "count_mismatch"
        and item.image_path is not None
        and item.label_path is not None
    )


def confirm_label_counts(
    mismatch: LabelCountMismatch, handoff_path: str | Path
) -> None:
    """Record that the board really looks like this label.

    The entry holds for exactly this label content: saving other boxes later
    brings the question back.

    Raises:
        PendingAnnotationError: If the label changed since it was shown.
    """
    if _sha256_file(mismatch.label_path) != mismatch.label_sha256:
        raise PendingAnnotationError(
            f"標註在詢問期間已經改過，請重新檢查：{mismatch.label_path.name}"
        )
    entry = {
        "confirmed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sample_id": mismatch.sample_id,
        "label_name": mismatch.label_path.name,
        "label_sha256": mismatch.label_sha256,
        "missing": mismatch.missing,
        "extra": mismatch.extra,
    }
    _append_job_entries(
        Path(handoff_path).expanduser().resolve().parent / COUNT_CONFIRMATION_LOG,
        [entry],
    )


def _confirmed_label_counts(handoff: Path) -> frozenset[tuple[str, str]]:
    """Return the (sample, label content) pairs somebody decided to keep."""
    return _read_job_entries(handoff.parent / COUNT_CONFIRMATION_LOG)


def corrected_sample_ids(handoff_path: str | Path) -> frozenset[str]:
    """Return the samples of this job whose boxes a person changed.

    Raises:
        PendingAnnotationError: If the record exists but cannot be read.
    """
    log = Path(handoff_path).expanduser().resolve().parent / CORRECTION_LOG
    return frozenset(sample_id for sample_id, _label in _read_job_entries(log))


def _record_corrections(
    planned: list[_PlannedPromotion], handoff: Path
) -> None:
    """Note which labels are a person's work, not the model's own boxes.

    The manifest keeps the operator's verdict, and 確認 NG is also the verdict
    of a board whose missing box was then added.
    """
    _append_job_entries(
        handoff.parent / CORRECTION_LOG,
        [
            {
                "corrected_at": datetime.now(timezone.utc).isoformat(
                    timespec="seconds"
                ),
                "sample_id": promotion.sample_id,
                "label_sha256": _sha256_file(promotion.pending_label),
            }
            for promotion in planned
            if promotion.boxes_changed
        ],
    )


def _append_job_entries(log: Path, entries: list[dict[str, Any]]) -> None:
    if not entries:
        return
    last_line_cut_off = log.is_file() and log.read_bytes()[-1:] not in {b"", b"\n"}
    with log.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write("\n" if last_line_cut_off else "")
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")


def _read_job_entries(log: Path) -> frozenset[tuple[str, str]]:
    """Return the (sample, label content) pairs of one job record.

    A line that was cut off says nothing, so it is skipped instead of stopping
    the job: a count is asked about again, a correction does not count as one.
    """
    if not log.is_file():
        return frozenset()
    try:
        lines = log.read_bytes().splitlines()
    except OSError as exc:
        raise PendingAnnotationError(f"補標紀錄無法讀取：{log}: {exc}") from exc
    entries: set[tuple[str, str]] = set()
    for line in filter(None, lines):
        try:
            entry = json.loads(line)
            entries.add((str(entry["sample_id"]), str(entry["label_sha256"])))
        except (ValueError, KeyError, TypeError) as exc:
            logger.warning("Ignoring an unreadable line in %s: %s", log, exc)
    return frozenset(entries)


def promote_completed_pending(
    dataset_root: str | Path,
    class_names: list[str],
    handoff_path: str | Path,
) -> PendingPromotionReport:
    """Promote explicitly saved LabelImg labels into ``raw`` safely.

    A pending image remains pending when its label file does not exist.
    Non-empty labels must pass class and bounding-box validation. An empty
    missed-detection label is rejected; only an explicit verified-background
    review may promote an empty label.
    """
    root = Path(dataset_root).expanduser().resolve()
    handoff = Path(handoff_path).expanduser().resolve()
    reconcile_pending_label_sidecars(root, class_names, handoff)
    images_dir, labels_dir, _classes_file = configure_pending_workspace(
        root, class_names
    )
    pending_manifest = root / "review_pending" / "manifest.csv"
    if not pending_manifest.is_file():
        raise PendingAnnotationError(
            f"Pending annotation manifest not found: {pending_manifest}"
        )

    with _target_lock(root):
        pending_rows = _read_csv(pending_manifest)
        pending_scope = _handoff_pending_scope(handoff, root)
        confirmed_counts = _confirmed_label_counts(handoff)
        ready_manifest = root / "metadata" / "review_dataset_manifest.csv"
        ready_by_id = {
            str(row.get("sample_id") or row.get("image_sha256") or ""): row
            for row in _read_csv(ready_manifest)
            if str(row.get("sample_id") or row.get("image_sha256") or "")
        }
        remaining: list[dict[str, str]] = []

        # Phase 1: validate and resolve every row before touching any file. A
        # rejected label must not leave earlier rows half-moved, because a
        # pending image that was already deleted can never be promoted again.
        planned: list[_PlannedPromotion] = []
        for row in pending_rows:
            row_sample_id = str(
                row.get("sample_id") or row.get("image_sha256") or ""
            )
            if pending_scope is not None and row_sample_id not in pending_scope:
                remaining.append(row)
                continue
            image_path = _managed_path(
                row.get("output_image"), images_dir, field_name="output_image"
            )
            if image_path is None or not image_path.is_file():
                remaining.append(row)
                continue
            label_path = _pending_label_path(row, image_path, labels_dir)
            inspection = _inspect_pending_label(
                row, label_path, class_names, confirmed_counts
            )
            if inspection.status in {
                "missing_label",
                "unchanged_draft",
                "count_mismatch",
            }:
                remaining.append(row)
                continue
            if inspection.status == "invalid_label":
                label_name = label_path.name if label_path is not None else "unknown.txt"
                raise PendingAnnotationError(
                    f"標註內容不正確，這次沒有加入任何資料：{label_name}\n"
                    f"{inspection.detail}\n"
                    "請重新開啟標註工具修正這張後再試一次。"
                )
            if inspection.status == "missing_required_box":
                raise PendingAnnotationError(
                    f"漏檢影像 {image_path.name} 尚未框出目標，這次沒有加入任何資料。\n"
                    "請在標註工具至少畫一個正確框並儲存；"
                    "若影像中其實沒有目標，請回到檢測複核畫面改選「影像中沒有目標」。"
                )
            if inspection.status != "complete":
                raise PendingAnnotationError(
                    f"Unsupported annotation state for {image_path.name}: "
                    f"{inspection.status}"
                )
            if label_path is None:
                raise PendingAnnotationError(
                    f"Completed annotation has no label path: {image_path.name}"
                )
            label_text = inspection.label_text

            image_sha256 = str(row.get("image_sha256") or "") or _sha256_file(
                image_path
            )
            sample_id = str(row.get("sample_id") or "") or image_sha256[:24]
            output_image = (
                root / "raw" / "images"
                / f"review_{sample_id}{image_path.suffix.lower()}"
            )
            output_label = root / "raw" / "labels" / f"review_{sample_id}.txt"
            normalized_names = json.dumps(
                [str(name) for name in class_names],
                ensure_ascii=False,
                separators=(",", ":"),
            )
            planned.append(
                _PlannedPromotion(
                    sample_id=sample_id,
                    pending_image=image_path,
                    pending_label=label_path,
                    output_image=output_image,
                    output_label=output_label,
                    label_text=label_text,
                    ready_row={
                        "source_manifest": str(row.get("config_snapshot_path") or ""),
                        "review_label": str(row.get("review_label") or ""),
                        "review_note": str(row.get("review_note") or ""),
                        "source_image": str(row.get("source_image") or image_path),
                        "output_image": str(output_image),
                        "output_label": str(output_label),
                        "annotation_status": (
                            "verified_annotation"
                            if label_text.strip()
                            else "verified_empty"
                        ),
                        "sample_id": sample_id,
                        "image_sha256": image_sha256,
                        "product": str(row.get("product") or ""),
                        "area": str(row.get("area") or ""),
                        "timestamp": str(row.get("timestamp") or ""),
                        "status": str(row.get("status") or ""),
                        "decision_reasons": str(row.get("decision_reasons") or ""),
                        "model_version": str(row.get("model_version") or ""),
                        "class_names_json": normalized_names,
                        "class_map_json": str(row.get("class_map_json") or "{}"),
                        "class_schema_hash": _class_schema_hash(class_names),
                    },
                    boxes_changed=_label_changed_since_handoff(row, label_path),
                )
            )

        # Phase 2: publish the validated evidence. A failure here leaves the
        # pending queue untouched, so the whole job is simply retried.
        _record_corrections(planned, handoff)
        if planned:
            (root / "raw" / "images").mkdir(parents=True, exist_ok=True)
            (root / "raw" / "labels").mkdir(parents=True, exist_ok=True)
        for promotion in planned:
            _copy_atomic(promotion.pending_image, promotion.output_image)
            _write_text_atomic(promotion.output_label, promotion.label_text)
            ready_by_id[promotion.sample_id] = promotion.ready_row
        promoted = len(planned)

        ready_rows = sorted(
            ready_by_id.values(), key=lambda row: str(row.get("sample_id") or "")
        )
        job_remaining_count = (
            len(remaining)
            if pending_scope is None
            else sum(
                str(row.get("sample_id") or row.get("image_sha256") or "")
                in pending_scope
                for row in remaining
            )
        )
        _write_csv_atomic(ready_manifest, READY_FIELDS, ready_rows)
        _write_csv_atomic(pending_manifest, PENDING_FIELDS, remaining)
        _rebuild_master_manifests(root.parents[1])
        _update_handoff_counts(
            handoff,
            root,
            promoted_count=promoted,
            total_ready_count=len(ready_rows),
            remaining_count=job_remaining_count,
        )

        # Phase 3: retire the pending evidence only after the manifests own it.
        # A failure before this point leaves a retryable queue; a failure here
        # leaves harmless orphans that the job workspace rebuild removes.
        for promotion in planned:
            for path in (
                promotion.pending_image,
                promotion.pending_label,
                _verification_receipt_path(promotion.pending_label),
            ):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "Promoted sample %s but could not remove its pending "
                        "evidence: %s",
                        promotion.sample_id,
                        path,
                    )

    return PendingPromotionReport(
        promoted_count=promoted,
        remaining_count=job_remaining_count,
        total_ready_count=len(ready_rows),
        handoff_path=handoff,
    )


def _handoff_pending_scope(
    handoff_path: Path, dataset_root: Path
) -> set[str] | None:
    """Return schema-v3 sample IDs owned by this immutable operator job."""
    try:
        payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PendingAnnotationError(f"Unable to read handoff: {exc}") from exc
    if not isinstance(payload, dict):
        raise PendingAnnotationError("Invalid handoff payload.")
    try:
        schema_version = int(payload.get("schema_version", 0))
    except (TypeError, ValueError) as exc:
        raise PendingAnnotationError("Invalid handoff schema version.") from exc
    if schema_version < 3:
        return None
    for target in payload.get("targets", []):
        if not isinstance(target, dict):
            continue
        target_root = Path(str(target.get("dataset_root") or "")).resolve()
        if target_root != dataset_root:
            continue
        raw_ids = target.get("pending_sample_ids")
        if not isinstance(raw_ids, list):
            raise PendingAnnotationError("Job pending sample IDs are invalid.")
        return {str(sample_id) for sample_id in raw_ids if str(sample_id)}
    raise PendingAnnotationError("The handoff does not contain this dataset target.")


def validate_yolo_label_text(label_text: str, num_classes: int) -> list[str]:
    """Validate one YOLO detection label, including empty negative labels."""
    errors: list[str] = []
    for line_number, raw_line in enumerate(label_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"line {line_number}: expected 5 values")
            continue
        try:
            class_id = int(parts[0])
            center_x, center_y, width, height = [float(value) for value in parts[1:]]
        except ValueError:
            errors.append(f"line {line_number}: invalid numeric value")
            continue
        if not 0 <= class_id < num_classes:
            errors.append(f"line {line_number}: class {class_id} is out of range")
        if any(
            not math.isfinite(value) or value < 0.0 or value > 1.0
            for value in (center_x, center_y, width, height)
        ):
            errors.append(f"line {line_number}: bounding box is out of range")
        if width <= 0.0 or height <= 0.0:
            errors.append(f"line {line_number}: width and height must be positive")
    return errors


def _pending_label_path(
    row: dict[str, str], image_path: Path, labels_dir: Path
) -> Path | None:
    label_value = str(row.get("output_label") or "")
    if label_value:
        return _managed_path(label_value, labels_dir, field_name="output_label")
    return labels_dir / f"{image_path.stem}.txt"


def _expected_counts(row: dict[str, str]) -> dict[str, int]:
    """Return the product's part counts, or nothing when the job has none.

    Jobs created before the counts were recorded, and products that list no
    expected parts, leave the field empty and keep working unchecked.
    """
    text = str(row.get("expected_class_counts_json") or "").strip()
    if not text:
        return {}
    try:
        counts = json.loads(text)
    except json.JSONDecodeError:
        counts = None
    if not isinstance(counts, dict) or any(
        type(count) is not int or count < 1 for count in counts.values()
    ):
        raise PendingAnnotationError(
            f"產品應有數量的紀錄損壞（樣本 {row.get('sample_id')}）：{text}"
        )
    return {str(name): count for name, count in counts.items()}


def _count_difference(
    row: dict[str, str], label_text: str, class_names: list[str]
) -> tuple[dict[str, int], dict[str, int]]:
    """Return which boxes the label lacks and which it has too many of."""
    expected = Counter(_expected_counts(row))
    # An operator who states that no part is in view has answered already.
    declared_empty = (
        str(row.get("review_label") or "").strip().lower() == "verified_empty"
        and not label_text.strip()
    )
    if not expected or declared_empty:
        return {}, {}
    actual = Counter(
        str(class_names[int(line.split()[0])])
        for line in label_text.splitlines()
        if line.strip()
    )
    return dict(sorted((expected - actual).items())), dict(
        sorted((actual - expected).items())
    )


def _describe_count_difference(missing: dict[str, int], extra: dict[str, int]) -> str:
    return "；".join(
        f"{word} " + "、".join(f"{name} {count} 個" for name, count in counts.items())
        for word, counts in (("少", missing), ("多", extra))
        if counts
    )


def _inspect_pending_label(
    row: dict[str, str],
    label_path: Path | None,
    class_names: list[str],
    confirmed_counts: Collection[tuple[str, str]],
) -> _PendingLabelInspection:
    """Classify one label with the exact criteria used by promotion."""
    if label_path is None or not label_path.is_file():
        return _PendingLabelInspection(
            "missing_label", detail="尚未建立或儲存標籤檔"
        )
    review_label = str(row.get("review_label") or "").strip().lower()
    reason = str(row.get("reason") or "").strip().lower()
    unchanged = not _label_changed_since_handoff(row, label_path)
    # LabelImg cannot save a label nobody changed. A draft whose boxes were
    # already confirmed therefore gets the count question without a save.
    if unchanged and reason != LABEL_COUNT_REASON:
        return _PendingLabelInspection(
            "unchanged_draft", detail=UNCHANGED_DRAFT_DETAIL
        )
    try:
        label_text = label_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return _PendingLabelInspection("invalid_label", detail=str(exc))
    errors = validate_yolo_label_text(label_text, len(class_names))
    if errors:
        return _PendingLabelInspection(
            "invalid_label", label_text, "; ".join(errors[:5])
        )
    if not label_text.strip() and (
        review_label == "false_negative"
        or reason == "missed_detection_requires_box_annotation"
    ):
        return _PendingLabelInspection(
            "missing_required_box", label_text, "漏檢目標尚未畫框"
        )
    missing, extra = _count_difference(row, label_text, class_names)
    sample_id = str(row.get("sample_id") or row.get("image_sha256") or "")
    if (missing or extra) and (
        sample_id,
        _sha256_file(label_path),
    ) not in confirmed_counts:
        return _PendingLabelInspection(
            "count_mismatch",
            label_text,
            "框數和產品設定不同：" + _describe_count_difference(missing, extra),
            missing,
            extra,
        )
    if unchanged and not (missing or extra):
        return _PendingLabelInspection(
            "unchanged_draft", detail=UNCHANGED_DRAFT_DETAIL
        )
    return _PendingLabelInspection("complete", label_text)


def _label_changed_since_handoff(row: dict[str, str], label_path: Path) -> bool:
    """Return whether an operator produced or changed the pending label.

    Correction cases may contain an automatically generated draft. Merely
    closing LabelImg must not promote that unverified draft into training.
    """
    if _has_matching_verification_receipt(label_path):
        return True
    baseline = str(row.get("label_baseline_sha256") or "").strip().lower()
    if baseline == MISSING_LABEL_BASELINE:
        return True
    if not baseline:
        # Legacy missed-detection rows never had a generated draft. Legacy
        # correction rows are unsafe because save intent cannot be proven.
        return str(row.get("reason") or "") not in CORRECTION_REASONS
    if len(baseline) != 64 or any(
        char not in "0123456789abcdef" for char in baseline
    ):
        raise PendingAnnotationError(
            f"Invalid label baseline for {label_path.name}."
        )
    return _sha256_file(label_path) != baseline


def record_label_verification(
    label_path: str | Path,
    labels_root: str | Path,
) -> Path:
    """Persist an auditable receipt for one label explicitly saved in LabelImg."""
    root = Path(labels_root).expanduser().resolve()
    path = Path(label_path).expanduser().resolve()
    if path.parent != root or path.suffix.lower() != ".txt":
        raise PendingAnnotationError(f"Unsafe verified label path: {path}")
    if path.name.lower() == "classes.txt" or not path.is_file():
        raise PendingAnnotationError(f"Verified label does not exist: {path}")
    receipt_path = _verification_receipt_path(path)
    _write_json_atomic(
        receipt_path,
        {
            "schema_version": VERIFICATION_RECEIPT_SCHEMA_VERSION,
            "label_name": path.name,
            "label_sha256": _sha256_file(path),
            "verified_at_unix_ns": time.time_ns(),
        },
    )
    return receipt_path


def _verification_receipt_path(label_path: Path) -> Path:
    return label_path.parent / ".verified" / f"{label_path.stem}.json"


def _has_matching_verification_receipt(label_path: Path) -> bool:
    receipt_path = _verification_receipt_path(label_path)
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    try:
        schema_version = int(payload.get("schema_version", 0))
    except (TypeError, ValueError):
        return False
    return (
        schema_version == VERIFICATION_RECEIPT_SCHEMA_VERSION
        and str(payload.get("label_name") or "") == label_path.name
        and str(payload.get("label_sha256") or "").lower()
        == _sha256_file(label_path)
    )


def _managed_path(
    raw_value: Any, allowed_root: Path, *, field_name: str
) -> Path | None:
    value = str(raw_value or "").strip()
    if not value:
        return None
    path = Path(value).expanduser().resolve()
    if not path.is_relative_to(allowed_root.resolve()):
        raise PendingAnnotationError(f"Unsafe {field_name}: {path}")
    return path


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise PendingAnnotationError(f"Unable to read {path}: {exc}") from exc


def _write_csv_atomic(
    path: Path, fields: list[str], rows: list[dict[str, str]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(
                [{field: str(row.get(field) or "") for field in fields} for row in rows]
            )
        temporary.replace(path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _rebuild_master_manifests(data_root: Path) -> None:
    try:
        with master_manifest_lock(data_root):
            ready: dict[tuple[str, str, str], dict[str, str]] = {}
            pending: dict[tuple[str, str, str], dict[str, str]] = {}
            for path in sorted(
                data_root.glob("*/*/metadata/review_dataset_manifest.csv")
            ):
                for row in _read_csv(path):
                    key = (
                        str(row.get("product") or ""),
                        str(row.get("area") or ""),
                        str(row.get("sample_id") or row.get("image_sha256") or ""),
                    )
                    ready[key] = row
            for path in sorted(data_root.glob("*/*/review_pending/manifest.csv")):
                for row in _read_csv(path):
                    key = (
                        str(row.get("product") or ""),
                        str(row.get("area") or ""),
                        str(
                            row.get("sample_id")
                            or row.get("config_snapshot_path")
                            or ""
                        ),
                    )
                    pending[key] = row
            _write_csv_atomic(
                data_root / "metadata" / "review_dataset_manifest.csv",
                READY_FIELDS,
                list(ready.values()),
            )
            _write_csv_atomic(
                data_root / ".operator_handoff" / "pending.csv",
                PENDING_FIELDS,
                list(pending.values()),
            )
    except DatasetManifestLockTimeoutError as exc:
        raise PendingAnnotationError(
            "The dataset-wide annotation manifest is already being rebuilt."
        ) from exc


def _update_handoff_counts(
    handoff_path: Path,
    dataset_root: Path,
    *,
    promoted_count: int,
    total_ready_count: int,
    remaining_count: int,
) -> None:
    if not handoff_path.is_file():
        raise PendingAnnotationError(f"Handoff file not found: {handoff_path}")
    try:
        payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PendingAnnotationError(f"Unable to update handoff: {exc}") from exc
    if not isinstance(payload, dict):
        raise PendingAnnotationError("Invalid handoff payload.")
    if int(payload.get("schema_version", 0)) >= 3:
        status_path = Path(str(payload.get("status_path") or "")).resolve()
        expected_status = handoff_path.parent / "status.json"
        if status_path != expected_status:
            raise PendingAnnotationError("Invalid operator job status path.")
        try:
            update_job_status(
                status_path,
                state="waiting_annotation" if remaining_count else "queued",
                message=(
                    f"尚有 {remaining_count} 張需要完成修正或儲存確認"
                    if remaining_count
                    else "補標完成，準備建立訓練資料快照"
                ),
                ready_count=total_ready_count,
                pending_count=remaining_count,
                progress=5 if not remaining_count else 0,
            )
        except OperatorJobError as exc:
            raise PendingAnnotationError(str(exc)) from exc
        return
    matched = False
    for target in payload.get("targets", []):
        if not isinstance(target, dict):
            continue
        if Path(str(target.get("dataset_root") or "")).resolve() != dataset_root:
            continue
        target["ready_count"] = promoted_count
        target["total_ready_count"] = total_ready_count
        target["pending_count"] = remaining_count
        matched = True
    if not matched:
        raise PendingAnnotationError("The handoff does not contain this dataset target.")
    payload["ready_count"] = promoted_count
    payload["total_ready_count"] = sum(
        int(target.get("total_ready_count", 0))
        for target in payload.get("targets", [])
        if isinstance(target, dict)
    )
    payload["pending_count"] = sum(
        int(target.get("pending_count", 0))
        for target in payload.get("targets", [])
        if isinstance(target, dict)
    )
    _write_json_atomic(handoff_path, payload)


def _class_schema_hash(class_names: list[str]) -> str:
    serialized = json.dumps(
        [str(name) for name in class_names],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    try:
        shutil.copy2(source, temporary)
        temporary.replace(destination)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


@contextmanager
def _target_lock(dataset_root: Path, timeout_seconds: float = 10.0) -> Iterator[None]:
    try:
        with dataset_manifest_lock(
            dataset_root,
            timeout_seconds=timeout_seconds,
        ):
            yield
    except DatasetManifestLockTimeoutError as exc:
        raise PendingAnnotationError(
            "This product/station annotation queue is already in use."
        ) from exc
