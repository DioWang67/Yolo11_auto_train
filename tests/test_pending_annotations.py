import csv
import hashlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pytest

from picture_tool.pending_annotations import (
    PENDING_FIELDS,
    PendingAnnotationError,
    configure_pending_job_workspace,
    configure_pending_workspace,
    confirm_label_counts,
    corrected_sample_ids,
    find_label_count_mismatches,
    inspect_pending_annotation_progress,
    promote_completed_pending,
    reconcile_pending_label_sidecars,
    record_label_verification,
    workspace_image_name,
)


def _pending_case(
    tmp_path: Path,
    label_text: str | None,
    *,
    review_label: str = "false_negative",
    reason: str = "missed_detection_requires_box_annotation",
    label_baseline_sha256: str = "",
) -> tuple[Path, Path]:
    dataset = tmp_path / "data" / "Cable1" / "A"
    images, labels, _classes = configure_pending_workspace(dataset, ["Black", "Red"])
    image = images / "review_sample1.jpg"
    image.write_bytes(b"image")
    label = labels / "review_sample1.txt"
    if label_text is not None:
        label.write_text(label_text, encoding="utf-8", newline="")
    manifest = dataset / "review_pending" / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PENDING_FIELDS)
        writer.writeheader()
        writer.writerow(
            {
                "sample_id": "sample1",
                "image_sha256": "",
                "product": "Cable1",
                "area": "A",
                "review_label": review_label,
                "reason": reason,
                "annotation_status": "pending",
                "source_image": str(image),
                "output_image": str(image),
                "output_label": str(label),
                "label_baseline_sha256": label_baseline_sha256,
                "config_snapshot_path": "case.json",
            }
        )
    handoff = tmp_path / "data" / ".operator_handoff" / "latest.json"
    handoff.parent.mkdir(parents=True)
    handoff.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "ready_count": 0,
                "pending_count": 1,
                "targets": [
                    {
                        "product": "Cable1",
                        "area": "A",
                        "dataset_root": str(dataset.resolve()),
                        "ready_count": 0,
                        "total_ready_count": 0,
                        "pending_count": 1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return dataset, handoff


def _scoped_handoff(tmp_path: Path, dataset: Path) -> Path:
    job_dir = tmp_path / "data" / ".operator_handoff" / "jobs" / "job-sidecar"
    job_dir.mkdir(parents=True)
    handoff = job_dir / "handoff.json"
    status = job_dir / "status.json"
    handoff.write_text(
        json.dumps(
            {
                "schema_version": 4,
                "status_path": str(status.resolve()),
                "targets": [
                    {
                        "product": "Cable1",
                        "area": "A",
                        "dataset_root": str(dataset.resolve()),
                        "pending_sample_ids": ["sample1"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    status.write_text("{}", encoding="utf-8")
    return handoff


def test_configure_pending_workspace_writes_labelimg_yolo_classes(tmp_path):
    dataset = tmp_path / "data" / "Cable1" / "A"

    _images, labels, predefined = configure_pending_workspace(
        dataset, ["Black", "Green"]
    )

    expected = "Black\nGreen\n"
    assert predefined.read_text(encoding="utf-8") == expected
    assert (labels / "classes.txt").read_text(encoding="utf-8") == expected


def test_promote_completed_pending_moves_valid_annotation_to_raw(tmp_path):
    dataset, handoff = _pending_case(tmp_path, "0 0.5 0.5 0.2 0.2\n")

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 1
    assert report.remaining_count == 0
    assert (dataset / "raw" / "images" / "review_sample1.jpg").is_file()
    assert (
        dataset / "raw" / "labels" / "review_sample1.txt"
    ).read_text(encoding="utf-8").startswith("0 ")
    payload = json.loads(handoff.read_text(encoding="utf-8"))
    assert payload["targets"][0]["pending_count"] == 0
    assert payload["targets"][0]["total_ready_count"] == 1


def test_promote_pending_keeps_case_without_saved_label(tmp_path):
    dataset, handoff = _pending_case(tmp_path, None)

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 0
    assert report.remaining_count == 1
    assert not (dataset / "raw" / "images").exists()


def test_reconcile_imports_job_sidecar_into_managed_labels(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, _legacy_handoff = _pending_case(
        tmp_path,
        draft,
        reason="false_detection_requires_correction",
        label_baseline_sha256=baseline,
    )
    handoff = _scoped_handoff(tmp_path, dataset)
    workspace, _tool_labels, _classes = configure_pending_job_workspace(
        dataset, ["Black", "Red"], handoff
    )
    sidecar = workspace / "review_sample1.txt"
    corrected = "1 0.4 0.5 0.3 0.2\n"
    sidecar.write_text(corrected, encoding="utf-8")

    reconciled_count = reconcile_pending_label_sidecars(
        dataset, ["Black", "Red"], handoff
    )

    labels = dataset / "review_pending" / "labels"
    managed_label = labels / "review_sample1.txt"
    assert reconciled_count == 1
    assert managed_label.read_text(encoding="utf-8") == corrected
    assert sidecar.read_text(encoding="utf-8") == corrected
    assert (labels / ".verified" / "review_sample1.json").is_file()
    progress = inspect_pending_annotation_progress(
        dataset, ["Black", "Red"], handoff
    )
    assert progress.completed_count == 1
    assert progress.pending_items == ()


def test_reconcile_rejects_invalid_job_sidecar_without_overwriting_draft(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, _legacy_handoff = _pending_case(
        tmp_path,
        draft,
        reason="false_detection_requires_correction",
        label_baseline_sha256=baseline,
    )
    handoff = _scoped_handoff(tmp_path, dataset)
    workspace, _tool_labels, _classes = configure_pending_job_workspace(
        dataset, ["Black", "Red"], handoff
    )
    (workspace / "review_sample1.txt").write_text(
        "9 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )

    with pytest.raises(PendingAnnotationError, match="out of range"):
        reconcile_pending_label_sidecars(dataset, ["Black", "Red"], handoff)

    labels = dataset / "review_pending" / "labels"
    assert (labels / "review_sample1.txt").read_text(encoding="utf-8") == draft
    assert not (labels / ".verified" / "review_sample1.json").exists()


def test_promote_automatically_recovers_labelimg_job_sidecar(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, _legacy_handoff = _pending_case(
        tmp_path,
        draft,
        reason="false_detection_requires_correction",
        label_baseline_sha256=baseline,
    )
    handoff = _scoped_handoff(tmp_path, dataset)
    workspace, _labels, _classes = configure_pending_job_workspace(
        dataset, ["Black", "Red"], handoff
    )
    corrected = "1 0.4 0.5 0.3 0.2\n"
    sidecar = workspace / "review_sample1.txt"
    sidecar.write_text(corrected, encoding="utf-8")

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 1
    assert report.remaining_count == 0
    assert (
        dataset / "raw" / "labels" / "review_sample1.txt"
    ).read_text(encoding="utf-8") == corrected
    assert sidecar.is_file()


def test_promote_pending_rejects_empty_false_negative_label(tmp_path):
    dataset, handoff = _pending_case(tmp_path, "")

    with pytest.raises(PendingAnnotationError, match="review_sample1.jpg"):
        promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert not (dataset / "raw" / "images").exists()


def test_promote_pending_accepts_explicit_verified_empty_background(tmp_path):
    dataset, handoff = _pending_case(
        tmp_path,
        "",
        review_label="verified_empty",
        reason="operator_verified_empty_background",
    )

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 1
    with (
        dataset / "metadata" / "review_dataset_manifest.csv"
    ).open("r", encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["annotation_status"] == "verified_empty"


def test_promote_pending_rejects_out_of_range_class(tmp_path):
    dataset, handoff = _pending_case(tmp_path, "9 0.5 0.5 0.2 0.2\n")

    with pytest.raises(PendingAnnotationError, match="out of range"):
        promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert (dataset / "review_pending" / "images" / "review_sample1.jpg").is_file()


def test_promote_pending_rejects_non_finite_coordinates(tmp_path):
    dataset, handoff = _pending_case(tmp_path, "0 nan 0.5 0.2 0.2\n")

    with pytest.raises(PendingAnnotationError, match="out of range"):
        promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert (dataset / "review_pending" / "images" / "review_sample1.jpg").is_file()


def _two_pending_cases(
    tmp_path: Path, first_label: str, second_label: str
) -> tuple[Path, Path]:
    """Build a two-row pending queue so partial-failure behavior is observable."""
    dataset = tmp_path / "data" / "Cable1" / "A"
    images, labels, _classes = configure_pending_workspace(dataset, ["Black", "Red"])
    rows = []
    for sample_id, text in (("sample1", first_label), ("sample2", second_label)):
        image = images / f"review_{sample_id}.jpg"
        image.write_bytes(f"image-{sample_id}".encode())
        label = labels / f"review_{sample_id}.txt"
        label.write_text(text, encoding="utf-8", newline="")
        rows.append(
            {
                "sample_id": sample_id,
                "image_sha256": "",
                "product": "Cable1",
                "area": "A",
                "review_label": "false_negative",
                "reason": "missed_detection_requires_box_annotation",
                "annotation_status": "pending",
                "source_image": str(image),
                "output_image": str(image),
                "output_label": str(label),
                "label_baseline_sha256": "",
                "config_snapshot_path": "case.json",
            }
        )
    manifest = dataset / "review_pending" / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PENDING_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    handoff = tmp_path / "data" / ".operator_handoff" / "latest.json"
    handoff.parent.mkdir(parents=True)
    handoff.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "ready_count": 0,
                "pending_count": 2,
                "targets": [
                    {
                        "product": "Cable1",
                        "area": "A",
                        "dataset_root": str(dataset.resolve()),
                        "ready_count": 0,
                        "total_ready_count": 0,
                        "pending_count": 2,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return dataset, handoff


@pytest.mark.parametrize(
    ("reason", "expected_prefix"),
    [
        ("missed_detection_requires_box_annotation", "1-補框"),
        ("false_detection_requires_correction", "2-刪錯框"),
        ("wrong_class_requires_correction", "3-改類別"),
        ("box_geometry_requires_correction", "4-調整框"),
        ("operator_uncertain_requires_review", "5-待確認"),
        ("something_new", "9-確認"),
    ],
)
def test_workspace_name_states_the_required_correction(reason, expected_prefix):
    name = workspace_image_name({"reason": reason}, Path("review_abc.jpg"))

    assert name == f"{expected_prefix}-review_abc.jpg"
    # Sorting groups identical work together in the LabelImg file list.
    assert name.startswith(expected_prefix[0])


def test_sidecar_written_under_the_task_name_is_still_reconciled(tmp_path):
    """LabelImg saves beside the renamed image; that label must still import."""
    dataset, handoff = _pending_case(tmp_path, None)
    scoped = _scoped_handoff(tmp_path, dataset)
    labels = dataset / "review_pending" / "labels"
    workspace, _tool_labels, _classes = configure_pending_job_workspace(
        dataset, ["Black", "Red"], scoped
    )
    assert [path.name for path in workspace.glob("*.jpg")] == [
        "1-補框-review_sample1.jpg"
    ]
    (workspace / "1-補框-review_sample1.txt").write_text(
        "1 0.5 0.5 0.2 0.2\n", encoding="utf-8", newline=""
    )

    reconciled = reconcile_pending_label_sidecars(
        dataset, ["Black", "Red"], scoped
    )

    assert reconciled == 1
    assert (labels / "review_sample1.txt").read_text(encoding="utf-8") == (
        "1 0.5 0.5 0.2 0.2\n"
    )


def test_sidecar_saved_under_the_legacy_name_is_not_lost(tmp_path):
    """A job already open when the naming changed must keep its saved work."""
    dataset, handoff = _pending_case(tmp_path, None)
    scoped = _scoped_handoff(tmp_path, dataset)
    labels = dataset / "review_pending" / "labels"
    workspace, _tool_labels, _classes = configure_pending_job_workspace(
        dataset, ["Black", "Red"], scoped
    )
    (workspace / "review_sample1.txt").write_text(
        "0 0.4 0.4 0.2 0.2\n", encoding="utf-8", newline=""
    )

    reconciled = reconcile_pending_label_sidecars(
        dataset, ["Black", "Red"], scoped
    )

    assert reconciled == 1
    assert (labels / "review_sample1.txt").read_text(encoding="utf-8") == (
        "0 0.4 0.4 0.2 0.2\n"
    )


def test_one_invalid_label_leaves_every_other_sample_untouched(tmp_path):
    """A rejected label must not half-move the rows validated before it."""
    dataset, handoff = _two_pending_cases(
        tmp_path, "0 0.5 0.5 0.2 0.2\n", "7 0.5 0.5 0.2 0.2\n"
    )

    with pytest.raises(PendingAnnotationError, match="沒有加入任何資料"):
        promote_completed_pending(dataset, ["Black", "Red"], handoff)

    pending_images = dataset / "review_pending" / "images"
    assert (pending_images / "review_sample1.jpg").is_file()
    assert (pending_images / "review_sample2.jpg").is_file()
    assert not (dataset / "raw" / "images" / "review_sample1.jpg").exists()
    assert not (dataset / "metadata" / "review_dataset_manifest.csv").exists()


def test_retry_after_correction_promotes_every_sample(tmp_path):
    """After the operator fixes the rejected label, nothing is left stranded."""
    dataset, handoff = _two_pending_cases(
        tmp_path, "0 0.5 0.5 0.2 0.2\n", "7 0.5 0.5 0.2 0.2\n"
    )
    with pytest.raises(PendingAnnotationError):
        promote_completed_pending(dataset, ["Black", "Red"], handoff)

    (dataset / "review_pending" / "labels" / "review_sample2.txt").write_text(
        "1 0.5 0.5 0.2 0.2\n", encoding="utf-8", newline=""
    )
    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 2
    assert report.remaining_count == 0
    with (dataset / "review_pending" / "manifest.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        assert list(csv.DictReader(handle)) == []
    assert (dataset / "raw" / "images" / "review_sample1.jpg").is_file()
    assert (dataset / "raw" / "images" / "review_sample2.jpg").is_file()


@pytest.mark.parametrize(
    "reason",
    ["false_detection_requires_correction", "box_geometry_requires_correction"],
)
def test_promote_pending_keeps_unchanged_generated_draft(tmp_path, reason):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, handoff = _pending_case(
        tmp_path,
        draft,
        reason=reason,
        label_baseline_sha256=baseline,
    )

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 0
    assert report.remaining_count == 1
    assert not (dataset / "raw" / "images").exists()


def test_promote_pending_accepts_operator_change_to_generated_draft(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, handoff = _pending_case(
        tmp_path,
        "1 0.5 0.5 0.2 0.2\n",
        reason="wrong_class_requires_correction",
        label_baseline_sha256=baseline,
    )

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 1
    assert report.remaining_count == 0


def test_promote_pending_accepts_explicit_save_when_content_is_unchanged(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, handoff = _pending_case(
        tmp_path,
        draft,
        reason="false_detection_requires_correction",
        label_baseline_sha256=baseline,
    )
    label = dataset / "review_pending" / "labels" / "review_sample1.txt"
    receipt = record_label_verification(label, label.parent)

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 1
    assert report.remaining_count == 0
    assert not receipt.exists()


def test_promote_pending_rejects_receipt_for_different_label_content(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, handoff = _pending_case(
        tmp_path,
        draft,
        reason="false_detection_requires_correction",
        label_baseline_sha256=baseline,
    )
    label = dataset / "review_pending" / "labels" / "review_sample1.txt"
    record_label_verification(label, label.parent)
    receipt = label.parent / ".verified" / "review_sample1.json"
    payload = json.loads(receipt.read_text(encoding="utf-8"))
    payload["label_sha256"] = "0" * 64
    receipt.write_text(json.dumps(payload), encoding="utf-8")

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 0
    assert report.remaining_count == 1


def test_pending_progress_does_not_count_unchanged_prefill_as_complete(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, handoff = _pending_case(
        tmp_path,
        draft,
        reason="false_detection_requires_correction",
        label_baseline_sha256=baseline,
    )

    progress = inspect_pending_annotation_progress(
        dataset, ["Black", "Red"], handoff
    )

    assert progress.total_count == 1
    assert progress.completed_count == 0
    assert len(progress.pending_items) == 1
    assert progress.pending_items[0].status == "unchanged_draft"
    assert "Ctrl+S" in progress.pending_items[0].detail


def test_pending_progress_counts_explicit_same_content_save(tmp_path):
    draft = "0 0.5 0.5 0.2 0.2\n"
    baseline = hashlib.sha256(draft.encode("utf-8")).hexdigest()
    dataset, handoff = _pending_case(
        tmp_path,
        draft,
        reason="false_detection_requires_correction",
        label_baseline_sha256=baseline,
    )
    label = dataset / "review_pending" / "labels" / "review_sample1.txt"
    record_label_verification(label, label.parent)

    progress = inspect_pending_annotation_progress(
        dataset, ["Black", "Red"], handoff
    )

    assert progress.total_count == 1
    assert progress.completed_count == 1
    assert progress.pending_items == ()


def test_schema3_promotion_only_processes_samples_owned_by_job(tmp_path):
    dataset, handoff = _pending_case(
        tmp_path, "0 0.5 0.5 0.2 0.2\n"
    )
    other_image = dataset / "review_pending" / "images" / "review_sample2.jpg"
    other_label = dataset / "review_pending" / "labels" / "review_sample2.txt"
    other_image.write_bytes(b"other-image")
    other_label.write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    pending_manifest = dataset / "review_pending" / "manifest.csv"
    with pending_manifest.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PENDING_FIELDS)
        writer.writerow(
            {
                "sample_id": "sample2",
                "product": "Cable1",
                "area": "A",
                "reason": "missed_detection_requires_box_annotation",
                "annotation_status": "pending",
                "output_image": str(other_image),
                "output_label": str(other_label),
                "label_baseline_sha256": "missing",
            }
        )
    payload = json.loads(handoff.read_text(encoding="utf-8"))
    status_path = handoff.parent / "status.json"
    payload["schema_version"] = 3
    payload["status_path"] = str(status_path.resolve())
    payload["targets"][0]["pending_sample_ids"] = ["sample1"]
    handoff.write_text(json.dumps(payload), encoding="utf-8")
    status_path.write_text("{}", encoding="utf-8")

    report = promote_completed_pending(dataset, ["Black", "Red"], handoff)

    assert report.promoted_count == 1
    assert report.remaining_count == 0
    with pending_manifest.open("r", encoding="utf-8", newline="") as handle:
        pending_rows = list(csv.DictReader(handle))
    assert [row["sample_id"] for row in pending_rows] == ["sample2"]
    assert other_image.is_file()


def test_schema3_annotation_workspace_contains_only_job_owned_images(tmp_path):
    dataset, handoff = _pending_case(tmp_path, None)
    shared_images = dataset / "review_pending" / "images"
    other_image = shared_images / "review_sample2.jpg"
    other_image.write_bytes(b"other-image")
    manifest = dataset / "review_pending" / "manifest.csv"
    with manifest.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PENDING_FIELDS)
        writer.writerow(
            {
                "sample_id": "sample2",
                "product": "Cable1",
                "area": "A",
                "reason": "missed_detection_requires_box_annotation",
                "annotation_status": "pending",
                "output_image": str(other_image),
                "output_label": str(
                    dataset / "review_pending" / "labels" / "review_sample2.txt"
                ),
                "label_baseline_sha256": "missing",
            }
        )
    job_dir = tmp_path / "data" / ".operator_handoff" / "jobs" / "job-1"
    job_dir.mkdir(parents=True)
    handoff = job_dir / "handoff.json"
    status = job_dir / "status.json"
    handoff.write_text(
        json.dumps(
            {
                "schema_version": 3,
                "status_path": str(status.resolve()),
                "targets": [
                    {
                        "dataset_root": str(dataset.resolve()),
                        "pending_sample_ids": ["sample1"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    status.write_text("{}", encoding="utf-8")

    workspace, labels, _classes = configure_pending_job_workspace(
        dataset, ["Black", "Red"], handoff
    )

    # The workspace holds only this job's image, and its name states the
    # correction the operator has to perform while keeping sample traceability.
    assert [path.name for path in workspace.glob("*.jpg")] == [
        "1-補框-review_sample1.jpg"
    ]
    assert labels == job_dir / "annotation_labels"
    progress = inspect_pending_annotation_progress(
        dataset, ["Black", "Red"], handoff
    )
    assert progress.total_count == 1

    payload = json.loads(handoff.read_text(encoding="utf-8"))
    payload["targets"][0]["pending_sample_ids"] = ["sample2"]
    handoff.write_text(json.dumps(payload), encoding="utf-8")
    workspace, _labels, _classes = configure_pending_job_workspace(
        dataset, ["Black", "Red"], handoff
    )
    assert [path.name for path in workspace.glob("*.jpg")] == [
        "1-補框-review_sample2.jpg"
    ]


# Two black wires and a red one: the counts the product is meant to have.
EXPECTED = {"Black": 2, "Red": 1}
COMPLETE = "0 0.2 0.5 0.1 0.2\n0 0.4 0.5 0.1 0.2\n1 0.6 0.5 0.1 0.2\n"
MISSING_A_BLACK = "0 0.2 0.5 0.1 0.2\n1 0.6 0.5 0.1 0.2\n"
WRONG_COLOUR = "0 0.2 0.5 0.1 0.2\n1 0.4 0.5 0.1 0.2\n1 0.6 0.5 0.1 0.2\n"
CLASS_NAMES = ["Black", "Red"]


def _counted_case(
    tmp_path: Path,
    label_text: str,
    *,
    expected: str = json.dumps(EXPECTED),
    review_label: str = "confirmed_ng",
    reason: str = "label_counts_differ_from_product",
) -> tuple[Path, Path]:
    """One saved label of a product whose part counts are known."""
    dataset, handoff = _pending_case(
        tmp_path,
        label_text,
        review_label=review_label,
        reason=reason,
        label_baseline_sha256="missing",
    )
    manifest = dataset / "review_pending" / "manifest.csv"
    with manifest.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["expected_class_counts_json"] = expected
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PENDING_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return dataset, handoff


def _raw_labels(dataset: Path) -> list[Path]:
    return list((dataset / "raw" / "labels").glob("*.txt"))


def test_a_label_that_fits_the_product_is_promoted_without_a_question(tmp_path):
    dataset, handoff = _counted_case(tmp_path, COMPLETE)

    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1


@pytest.mark.parametrize(
    ("label_text", "missing", "extra", "summary"),
    [
        (MISSING_A_BLACK, {"Black": 1}, {}, "少 Black 1 個"),
        (WRONG_COLOUR, {"Black": 1}, {"Red": 1}, "少 Black 1 個；多 Red 1 個"),
        (COMPLETE + "1 0.8 0.5 0.1 0.2\n", {}, {"Red": 1}, "多 Red 1 個"),
        ("", {"Black": 2, "Red": 1}, {}, "少 Black 2 個、Red 1 個"),
    ],
    ids=["missing box", "wrong colour", "extra box", "every box deleted"],
)
def test_a_label_that_does_not_fit_waits_for_a_decision(
    tmp_path, label_text, missing, extra, summary
):
    dataset, handoff = _counted_case(tmp_path, label_text)

    report = promote_completed_pending(dataset, CLASS_NAMES, handoff)
    progress = inspect_pending_annotation_progress(dataset, CLASS_NAMES, handoff)
    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)

    assert (report.promoted_count, report.remaining_count) == (0, 1)
    assert _raw_labels(dataset) == []
    (item,) = progress.pending_items
    assert item.status == "count_mismatch"
    assert summary in item.detail
    assert (mismatch.missing, mismatch.extra) == (missing, extra)
    assert mismatch.summary == summary


def test_a_confirmed_difference_trains_and_leaves_a_record(tmp_path):
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)

    confirm_label_counts(mismatch, handoff)

    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1
    (label,) = _raw_labels(dataset)
    assert label.read_text(encoding="utf-8") == MISSING_A_BLACK
    log = handoff.parent / "label_count_confirmations.jsonl"
    (entry,) = [json.loads(line) for line in log.read_text("utf-8").splitlines()]
    assert entry["sample_id"] == "sample1"
    assert entry["missing"] == {"Black": 1}
    assert entry["extra"] == {}
    assert entry["label_sha256"] == hashlib.sha256(
        MISSING_A_BLACK.encode()
    ).hexdigest()
    assert entry["confirmed_at"].endswith("+00:00")


@pytest.mark.parametrize("saved_again", [False, True])
def test_changing_a_confirmed_label_asks_again(tmp_path, saved_again):
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    confirm_label_counts(mismatch, handoff)

    mismatch.label_path.write_text(WRONG_COLOUR, encoding="utf-8", newline="")
    if saved_again:
        record_label_verification(mismatch.label_path, mismatch.label_path.parent)

    (again,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    assert again.summary == "少 Black 1 個；多 Red 1 個"
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 0


def test_a_decision_about_an_outdated_label_is_refused(tmp_path):
    """The label may be saved again while the question is on screen."""
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    mismatch.label_path.write_text(WRONG_COLOUR, encoding="utf-8", newline="")

    with pytest.raises(PendingAnnotationError, match="已經改過"):
        confirm_label_counts(mismatch, handoff)

    assert len(find_label_count_mismatches(dataset, CLASS_NAMES, handoff)) == 1


def test_saving_the_same_label_keeps_the_decision(tmp_path):
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    confirm_label_counts(mismatch, handoff)

    record_label_verification(mismatch.label_path, mismatch.label_path.parent)

    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()


def _set_draft_baseline(dataset: Path, draft: str) -> None:
    """Record the saved label as the generated draft nobody has touched."""
    manifest = dataset / "review_pending" / "manifest.csv"
    text = manifest.read_text(encoding="utf-8")
    baseline = hashlib.sha256(draft.encode()).hexdigest()
    manifest.write_text(text.replace(",missing,", f",{baseline},"), encoding="utf-8")


def test_an_untouched_draft_with_a_known_fault_is_not_questioned_yet(tmp_path):
    """The operator said the boxes are wrong; asking now would invite a blind yes."""
    dataset, handoff = _counted_case(
        tmp_path,
        MISSING_A_BLACK,
        review_label="wrong_box",
        reason="box_geometry_requires_correction",
    )
    _set_draft_baseline(dataset, MISSING_A_BLACK)

    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()
    (item,) = inspect_pending_annotation_progress(
        dataset, CLASS_NAMES, handoff
    ).pending_items
    assert item.status == "unchanged_draft"


def test_a_board_that_really_lacks_a_part_needs_no_change_in_the_tool(tmp_path):
    """LabelImg cannot save a label nobody changed, so the question comes anyway."""
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    _set_draft_baseline(dataset, MISSING_A_BLACK)
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 0

    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    confirm_label_counts(mismatch, handoff)

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1


def _corrections(handoff: Path) -> list[dict]:
    log = handoff.parent / "label_corrections.jsonl"
    if not log.is_file():
        return []
    return [json.loads(line) for line in log.read_text("utf-8").splitlines()]


def test_boxes_a_person_changed_are_recorded_for_the_job(tmp_path):
    dataset, handoff = _counted_case(tmp_path, COMPLETE)
    _set_draft_baseline(dataset, MISSING_A_BLACK)

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1

    (entry,) = _corrections(handoff)
    assert entry["sample_id"] == "sample1"
    assert entry["label_sha256"] == hashlib.sha256(COMPLETE.encode()).hexdigest()
    assert datetime.fromisoformat(entry["corrected_at"]).tzinfo is not None
    assert corrected_sample_ids(handoff) == {"sample1"}


def test_a_draft_kept_as_it_was_is_not_a_correction(tmp_path):
    """The boxes are still the model's own, so there is nothing new to learn."""
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    _set_draft_baseline(dataset, MISSING_A_BLACK)
    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    confirm_label_counts(mismatch, handoff)

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1

    assert _corrections(handoff) == []
    assert corrected_sample_ids(handoff) == frozenset()


def test_an_untouched_draft_without_expected_counts_still_waits(tmp_path):
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK, expected="")
    _set_draft_baseline(dataset, MISSING_A_BLACK)

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 0


def _tool_label(dataset: Path, handoff: Path) -> Path:
    """The label file LabelImg opens and saves for the job's only image."""
    workspace, tool_labels, _classes = configure_pending_job_workspace(
        dataset, CLASS_NAMES, handoff
    )
    (image,) = workspace.glob("*.jpg")
    return tool_labels / f"{image.stem}.txt"


def test_the_tool_shows_the_draft_of_a_job_image(tmp_path):
    dataset, _handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    handoff = _scoped_handoff(tmp_path, dataset)

    label = _tool_label(dataset, handoff)

    assert label.name == "6-核對框數-review_sample1.txt"
    assert label.read_text(encoding="utf-8") == MISSING_A_BLACK
    assert (label.parent / "classes.txt").read_text(encoding="utf-8") == "Black\nRed\n"


@pytest.mark.parametrize("with_receipt", [True, False])
def test_a_label_saved_in_the_tool_reaches_training(tmp_path, with_receipt):
    """Without a receipt: the window was closed or crashed before it was written."""
    dataset, _handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    _set_draft_baseline(dataset, MISSING_A_BLACK)
    handoff = _scoped_handoff(tmp_path, dataset)
    label = _tool_label(dataset, handoff)
    label.write_text(COMPLETE, encoding="utf-8")
    if with_receipt:
        record_label_verification(label, label.parent)

    # Opening the job again must not put the draft back over the saved work.
    assert _tool_label(dataset, handoff).read_text(encoding="utf-8") == COMPLETE
    report = promote_completed_pending(dataset, CLASS_NAMES, handoff)

    assert report.promoted_count == 1
    assert _raw_labels(dataset)[0].read_text(encoding="utf-8") == COMPLETE


def test_a_draft_only_opened_in_the_tool_is_not_taken_as_saved(tmp_path):
    dataset, _handoff = _counted_case(
        tmp_path, COMPLETE, review_label="wrong_box", reason="box_geometry_requires_correction"
    )
    _set_draft_baseline(dataset, COMPLETE)
    handoff = _scoped_handoff(tmp_path, dataset)
    _tool_label(dataset, handoff)

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 0


def test_a_correction_after_going_back_replaces_the_first_one(tmp_path):
    dataset, _handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    _set_draft_baseline(dataset, MISSING_A_BLACK)
    handoff = _scoped_handoff(tmp_path, dataset)
    label = _tool_label(dataset, handoff)
    label.write_text(WRONG_COLOUR, encoding="utf-8")
    record_label_verification(label, label.parent)
    assert len(find_label_count_mismatches(dataset, CLASS_NAMES, handoff)) == 1

    label = _tool_label(dataset, handoff)
    assert label.read_text(encoding="utf-8") == WRONG_COLOUR
    label.write_text(COMPLETE, encoding="utf-8")
    record_label_verification(label, label.parent)

    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1


def test_a_label_saved_beside_the_image_is_compared_too(tmp_path):
    dataset, _handoff = _counted_case(tmp_path, COMPLETE)
    handoff = _scoped_handoff(tmp_path, dataset)
    workspace, _labels, _classes = configure_pending_job_workspace(
        dataset, CLASS_NAMES, handoff
    )
    (image,) = workspace.glob("*.jpg")
    assert image.name.startswith("6-核對框數-")
    image.with_suffix(".txt").write_text(MISSING_A_BLACK, encoding="utf-8")

    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)

    assert mismatch.summary == "少 Black 1 個"


# Right number of boxes, but the operator reported them as wrong.
SWAPPED = "1 0.2 0.5 0.1 0.2\n0 0.4 0.5 0.1 0.2\n0 0.6 0.5 0.1 0.2\n"


def _swapped_case(tmp_path: Path) -> tuple[Path, Path]:
    """A generated draft with the right counts that still needs correction."""
    dataset, _handoff = _counted_case(
        tmp_path,
        SWAPPED,
        review_label="wrong_class",
        reason="wrong_class_requires_correction",
    )
    _set_draft_baseline(dataset, SWAPPED)
    return dataset, _scoped_handoff(tmp_path, dataset)


def _second_job(handoff: Path) -> Path:
    """Another job that owns the same sample."""
    job_dir = handoff.parent.parent / "job-second"
    job_dir.mkdir()
    payload = json.loads(handoff.read_text(encoding="utf-8"))
    payload["status_path"] = str((job_dir / "status.json").resolve())
    (job_dir / "status.json").write_text("{}", encoding="utf-8")
    second = job_dir / "handoff.json"
    second.write_text(json.dumps(payload), encoding="utf-8")
    return second


def _save_in_tool(label: Path, text: str, *, at_ns: int | None = None) -> None:
    label.write_text(text, encoding="utf-8")
    if at_ns is not None:
        os.utime(label, ns=(at_ns, at_ns))
    record_label_verification(label, label.parent)


@pytest.mark.parametrize("checks_before", [0, 1, 2])
def test_the_opened_draft_does_not_replace_a_label_saved_beside_the_image(
    tmp_path, checks_before
):
    """Save As in LabelImg starts in the image folder."""
    dataset, handoff = _swapped_case(tmp_path)
    workspace, _labels, _classes = configure_pending_job_workspace(
        dataset, CLASS_NAMES, handoff
    )
    (image,) = workspace.glob("*.jpg")
    image.with_suffix(".txt").write_text(COMPLETE, encoding="utf-8")

    for _check in range(checks_before):
        find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    report = promote_completed_pending(dataset, CLASS_NAMES, handoff)

    assert report.promoted_count == 1
    assert _raw_labels(dataset)[0].read_text(encoding="utf-8") == COMPLETE


def test_a_kept_label_beside_the_image_is_the_one_that_trains(tmp_path):
    dataset, handoff = _swapped_case(tmp_path)
    workspace, _labels, _classes = configure_pending_job_workspace(
        dataset, CLASS_NAMES, handoff
    )
    (image,) = workspace.glob("*.jpg")
    image.with_suffix(".txt").write_text(MISSING_A_BLACK, encoding="utf-8")

    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    confirm_label_counts(mismatch, handoff)

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1
    assert _raw_labels(dataset)[0].read_text(encoding="utf-8") == MISSING_A_BLACK


@pytest.mark.parametrize("beside_first", [True, False])
def test_the_label_saved_last_wins_whichever_folder_it_is_in(tmp_path, beside_first):
    dataset, handoff = _swapped_case(tmp_path)
    label = _tool_label(dataset, handoff)
    beside = handoff.parent / "annotation_images" / label.name
    now = time.time_ns()
    earlier, later = now + 1_000_000_000, now + 2_000_000_000
    beside.write_text(MISSING_A_BLACK if beside_first else COMPLETE, encoding="utf-8")
    beside_time = earlier if beside_first else later
    os.utime(beside, ns=(beside_time, beside_time))
    _save_in_tool(
        label,
        COMPLETE if beside_first else MISSING_A_BLACK,
        at_ns=later if beside_first else earlier,
    )

    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()
    assert _tool_label(dataset, handoff).read_text(encoding="utf-8") == COMPLETE
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1
    assert _raw_labels(dataset)[0].read_text(encoding="utf-8") == COMPLETE


@pytest.mark.parametrize("older_job_was_saved", [False, True])
def test_resuming_an_older_job_keeps_the_newer_correction(
    tmp_path, older_job_was_saved
):
    dataset, older = _swapped_case(tmp_path)
    newer = _second_job(older)
    older_label = _tool_label(dataset, older)
    now = time.time_ns()
    if older_job_was_saved:
        # The window ended before this one was taken over.
        _save_in_tool(older_label, MISSING_A_BLACK, at_ns=now + 1_000_000_000)
    _save_in_tool(_tool_label(dataset, newer), COMPLETE, at_ns=now + 2_000_000_000)
    assert find_label_count_mismatches(dataset, CLASS_NAMES, newer) == ()

    assert _tool_label(dataset, older).parent == older_label.parent
    report = promote_completed_pending(dataset, CLASS_NAMES, older)

    assert report.promoted_count == 1
    assert _raw_labels(dataset)[0].read_text(encoding="utf-8") == COMPLETE


def test_reopening_an_older_job_shows_the_newer_correction(tmp_path):
    dataset, older = _swapped_case(tmp_path)
    newer = _second_job(older)
    _tool_label(dataset, older)
    _save_in_tool(_tool_label(dataset, newer), COMPLETE)
    find_label_count_mismatches(dataset, CLASS_NAMES, newer)

    assert _tool_label(dataset, older).read_text(encoding="utf-8") == COMPLETE


def test_a_damaged_sync_record_neither_blocks_nor_verifies_a_draft(tmp_path, caplog):
    dataset, handoff = _swapped_case(tmp_path)
    label = _tool_label(dataset, handoff)
    (label.parent / ".synced.json").write_text("{", encoding="utf-8")

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 0
    assert ".synced.json" in caplog.text


@pytest.mark.parametrize("damaged", ['{"sample_id": "sam', "[]", "{}", "\udcff"])
def test_a_half_written_decision_is_asked_again_and_blocks_nothing(
    tmp_path, damaged, caplog
):
    """Power can fail while a line is appended."""
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK)
    log = handoff.parent / "label_count_confirmations.jsonl"
    log.write_bytes(damaged.encode("utf-8", "surrogateescape"))

    (mismatch,) = find_label_count_mismatches(dataset, CLASS_NAMES, handoff)
    assert log.name in caplog.text
    confirm_label_counts(mismatch, handoff)

    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1


def test_jobs_without_expected_counts_work_as_before_and_are_reported(tmp_path):
    dataset, handoff = _counted_case(tmp_path, MISSING_A_BLACK, expected="")

    progress = inspect_pending_annotation_progress(dataset, CLASS_NAMES, handoff)

    assert progress.unchecked_count == 1
    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1


def test_an_explicitly_empty_background_is_not_questioned(tmp_path):
    dataset, handoff = _counted_case(
        tmp_path, "", review_label="verified_empty", reason="verified_background"
    )

    assert find_label_count_mismatches(dataset, CLASS_NAMES, handoff) == ()
    assert promote_completed_pending(dataset, CLASS_NAMES, handoff).promoted_count == 1


@pytest.mark.parametrize("damaged", ["{", "[]", '{"Black": "two"}', '{"Black": -1}'])
def test_damaged_expected_counts_stop_the_promotion(tmp_path, damaged):
    dataset, handoff = _counted_case(tmp_path, COMPLETE, expected=damaged)

    with pytest.raises(PendingAnnotationError, match="sample1"):
        promote_completed_pending(dataset, CLASS_NAMES, handoff)

    assert _raw_labels(dataset) == []
