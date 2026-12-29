"""Validated handoff contract from yolo11_inference to the training GUI."""

from __future__ import annotations

import copy
import csv
import filecmp
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from picture_tool.pending_annotations import (
    PendingAnnotationError,
    corrected_sample_ids,
    validate_yolo_label_text,
)
from picture_tool.station_rules import StationRules, parse_station_rules
from picture_tool.train.finetune_recipe import (
    apply_colour_safe_augmentation,
    apply_finetune_training,
    apply_fresh_training,
)
from picture_tool.workspace_paths import (
    WorkspaceConfigurationError,
    WorkspacePaths,
)
from picture_tool.quality.operator_dataset_conflicts import (
    OperatorDatasetConflictError,
    analysis_payload,
    analyze_operator_dataset,
    filter_manifest_rows,
    write_json_atomic as write_conflict_report_atomic,
)


class OperatorHandoffError(ValueError):
    """Raised when an inference-to-training handoff is invalid or unsafe."""


OPERATOR_MIN_INSTANCES_PER_CLASS = 5
OPERATOR_MIN_TRAIN_INSTANCES_PER_CLASS = 3
OPERATOR_MIN_TEST_INSTANCES_PER_CLASS = 5
OPERATOR_MIN_IMAGES_PER_SPLIT = (("train", 3), ("val", 5), ("test", 10))
OPERATOR_MIN_PRECISION = 0.80
OPERATOR_MIN_RECALL = 0.90
OPERATOR_MIN_MAP50 = 0.80
OPERATOR_MIN_MAP50_95 = 0.50
OPERATOR_MAX_METRIC_REGRESSION = 0.02
DEFAULT_PRODUCTION_CONFIDENCE = 0.40
DEFAULT_OPERATOR_AUGMENTATIONS_PER_IMAGE = 20
MAX_OPERATOR_AUGMENTATIONS_PER_IMAGE = 50
YOLO_IMAGE_SUFFIXES = frozenset(
    {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
)
TERMINAL_OPERATOR_JOB_STATES = frozenset({"deployed", "failed", "cancelled"})
POSITION_MODE_AUTO = "auto"
POSITION_MODE_YOLO_ONLY = "yolo_only"
POSITION_MODE_CALIBRATE_VALIDATE = "calibrate_validate"
POSITION_TRAINING_MODES = frozenset(
    {
        POSITION_MODE_AUTO,
        POSITION_MODE_YOLO_ONLY,
        POSITION_MODE_CALIBRATE_VALIDATE,
    }
)
#: A retrain continues the deployed model on reviewed production images. A new
#: model starts from the generic pretrained base on images an engineer picked
#: and labelled in the inference GUI --- for a product the station has never
#: had, or to start an existing one over.
JOB_KIND_RETRAIN = "retrain"
JOB_KIND_NEW_MODEL = "new_model"
JOB_KINDS = frozenset({JOB_KIND_RETRAIN, JOB_KIND_NEW_MODEL})
#: Where a new model starts, relative to the training project like
#: ``default_pipeline.yaml``'s ``yolo_training.model``.
NEW_MODEL_BASE_WEIGHTS = "./models/yolo11n.pt"
POSITION_ACTIVATION_PRESERVE = "preserve"
POSITION_ACTIVATION_ENABLE_AFTER_GATE = "enable_after_gate"
POSITION_ACTIVATION_MODES = frozenset(
    {
        POSITION_ACTIVATION_PRESERVE,
        POSITION_ACTIVATION_ENABLE_AFTER_GATE,
    }
)


@dataclass(frozen=True)
class OperatorTrainingOptions:
    """Validated job-scoped options supplied by the inference UI."""

    epochs: int = 20
    augmentations_per_image: int = 20
    batch: int = 8
    imgsz: int = 640
    position_training_mode: str = POSITION_MODE_AUTO
    position_activation: str = POSITION_ACTIVATION_PRESERVE


@dataclass(frozen=True)
class PositionGoldenSummary:
    """Immutable position-golden cohorts resolved from the review manifest."""

    ok_sample_ids: tuple[str, ...] = ()
    ng_sample_ids: tuple[str, ...] = ()

    @property
    def all_sample_ids(self) -> tuple[str, ...]:
        return tuple(sorted(set(self.ok_sample_ids) | set(self.ng_sample_ids)))


@dataclass(frozen=True)
class OperatorResumeCheckpoint:
    """A checkpoint proven to belong to one operator job snapshot."""

    path: Path
    completed_epochs: int
    completed_before_run: int
    native_resume: bool


@dataclass(frozen=True)
class OperatorTarget:
    """One product/area target included in a handoff."""

    product: str
    area: str
    dataset_root: Path
    ready_count: int
    pending_count: int
    total_ready_count: int = 0
    class_names: tuple[str, ...] = ()
    observed_class_map: tuple[tuple[int, str], ...] = ()
    class_schema_hash: str = ""
    class_contract_required: bool = False
    sample_ids: tuple[str, ...] = ()
    pending_sample_ids: tuple[str, ...] = ()
    #: The inspection rules the station's line runs (schema 7, or carried
    #: through a portable package). ``None`` for a product never deployed.
    station_rules: StationRules | None = None


@dataclass(frozen=True)
class OperatorHandoff:
    """Validated operator handoff loaded from JSON."""

    path: Path
    data_root: Path
    inference_models_dir: Path
    ready_count: int
    pending_count: int
    targets: tuple[OperatorTarget, ...]
    inference_station_data_dir: Path | None = None
    inference_project_root: Path | None = None
    job_id: str = ""
    status_path: Path | None = None
    training_options: OperatorTrainingOptions = OperatorTrainingOptions()
    schema_version: int = 1
    job_kind: str = JOB_KIND_RETRAIN

    @property
    def is_new_model(self) -> bool:
        return self.job_kind == JOB_KIND_NEW_MODEL

    @property
    def selected_target(self) -> OperatorTarget:
        """Return the single product/station handled by the OP workflow."""
        active = [
            target
            for target in self.targets
            if target.ready_count > 0
            or target.total_ready_count > 0
            or target.pending_count > 0
        ]
        if len(active) != 1:
            raise OperatorHandoffError(
                "Operator handoff must contain exactly one trainable or pending product/area."
            )
        return active[0]


def resolve_latest_operator_handoff(training_root: str | Path) -> Path:
    """Resolve the mutable latest pointer to one immutable resumable job.

    Args:
        training_root: Root of this training repository.

    Returns:
        The job-scoped ``handoff.json`` path.

    Raises:
        OperatorHandoffError: If the pointer, job path, or status is unsafe.
    """
    root = Path(training_root).expanduser().resolve()
    workspace_paths: WorkspacePaths | None = None
    try:
        workspace_paths = WorkspacePaths.discover(root)
    except WorkspaceConfigurationError:
        workspace_paths = None
    legacy_operator_root = (root / "data" / ".operator_handoff").resolve()
    operator_roots: list[Path] = []
    if workspace_paths is not None:
        operator_roots.append(
            (workspace_paths.training_data / ".operator_handoff").resolve()
        )
    if legacy_operator_root not in operator_roots:
        operator_roots.append(legacy_operator_root)
    roots_with_latest = [
        candidate
        for candidate in operator_roots
        if (candidate / "latest.json").is_file()
    ]
    if not roots_with_latest:
        raise OperatorHandoffError(
            "No operator training job is available. Submit reviewed images first."
        )

    first_error: OperatorHandoffError | None = None
    for operator_root in roots_with_latest:
        try:
            return _resolve_operator_handoff_candidate(
                operator_root=operator_root,
                training_root=root,
                legacy_operator_root=legacy_operator_root,
                workspace_paths=workspace_paths,
            )
        except OperatorHandoffError as exc:
            if first_error is None:
                first_error = exc

    # Root ordering is deterministic (canonical, then legacy). Keeping the
    # first validation error also preserves the historical single-root error.
    if first_error is None:
        raise OperatorHandoffError(
            "No operator training job is available. Submit reviewed images first."
        )
    raise first_error


def _resolve_operator_handoff_candidate(
    *,
    operator_root: Path,
    training_root: Path,
    legacy_operator_root: Path,
    workspace_paths: WorkspacePaths | None,
) -> Path:
    """Validate one root's latest pointer and return a resumable handoff."""
    latest_path = operator_root / "latest.json"
    try:
        latest_payload = json.loads(latest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperatorHandoffError(
            f"Unable to read the latest operator job: {exc}"
        ) from exc
    if not isinstance(latest_payload, dict):
        raise OperatorHandoffError("The latest operator job pointer is invalid.")

    job_id = str(latest_payload.get("job_id") or "").strip()
    _validate_segment(job_id, "job_id")
    job_root = (operator_root / "jobs" / job_id).resolve()
    jobs_root = (operator_root / "jobs").resolve()
    if not job_root.is_relative_to(jobs_root):
        raise OperatorHandoffError("The latest operator job path is unsafe.")

    handoff_path = job_root / "handoff.json"
    status_path = job_root / "status.json"
    if not handoff_path.is_file() or not status_path.is_file():
        raise OperatorHandoffError(
            f"The latest operator job is incomplete: {job_id}"
        )
    try:
        immutable_payload = json.loads(handoff_path.read_text(encoding="utf-8"))
        status_payload = json.loads(status_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperatorHandoffError(
            f"Unable to read operator job {job_id}: {exc}"
        ) from exc
    if not isinstance(immutable_payload, dict) or not isinstance(status_payload, dict):
        raise OperatorHandoffError(f"Operator job {job_id} contains invalid JSON.")
    if str(immutable_payload.get("job_id") or "").strip() != job_id:
        raise OperatorHandoffError(
            "The latest operator job does not match its immutable handoff."
        )
    schema_version = immutable_payload.get("schema_version")
    if schema_version in {6, 7}:
        if workspace_paths is None:
            workspace_paths = _require_schema6_workspace(training_root)
        expected_operator_root = (
            workspace_paths.training_data / ".operator_handoff"
        ).resolve()
    elif schema_version in {1, 2, 3, 4, 5}:
        expected_operator_root = legacy_operator_root
    else:
        raise OperatorHandoffError("Unsupported operator handoff schema.")
    if operator_root != expected_operator_root:
        raise OperatorHandoffError(
            f"Schema-v{schema_version} latest pointer is outside its training data root."
        )
    state = str(status_payload.get("state") or "queued").strip().lower()
    if state in TERMINAL_OPERATOR_JOB_STATES:
        raise OperatorHandoffError(
            f"The latest operator job is already terminal ({state}). "
            "Submit or explicitly open another job."
        )
    return handoff_path


def _require_schema6_workspace(training_root: Path) -> WorkspacePaths:
    """Load the canonical workspace required by the schema-v6 trust boundary."""
    try:
        return WorkspacePaths.discover(training_root)
    except WorkspaceConfigurationError as exc:
        raise OperatorHandoffError(
            "Schema-v6 handoff requires a discoverable workspace contract."
        ) from exc


def _load_training_options(
    value: Any, *, schema_version: int
) -> OperatorTrainingOptions:
    """Validate job settings without trusting inference-side GUI input."""
    required = schema_version >= 4
    if value is None:
        if required:
            raise OperatorHandoffError(
                f"Schema-v{schema_version} handoff is missing training_options."
            )
        return OperatorTrainingOptions()
    if not isinstance(value, dict):
        raise OperatorHandoffError("training_options must be a mapping.")
    integer_options = {"epochs", "augmentations_per_image", "batch", "imgsz"}
    string_options = {"position_training_mode", "position_activation"}
    allowed = integer_options | string_options
    unexpected = set(value) - allowed
    if unexpected:
        raise OperatorHandoffError(
            "Unsupported training option(s): " + ", ".join(sorted(unexpected))
        )
    required_options = set(integer_options)
    if schema_version >= 5:
        required_options.update(string_options)
    missing = required_options - set(value)
    if required and missing:
        raise OperatorHandoffError(
            f"Schema-v{schema_version} handoff is missing training option(s): "
            + ", ".join(sorted(missing))
        )
    invalid_types = [
        key for key in value if key in integer_options and type(value[key]) is not int
    ]
    if invalid_types:
        raise OperatorHandoffError(
            "Training option(s) must be integers: "
            + ", ".join(sorted(invalid_types))
        )
    invalid_string_types = [
        key
        for key in value
        if key in string_options and not isinstance(value[key], str)
    ]
    if invalid_string_types:
        raise OperatorHandoffError(
            "Training option(s) must be strings: "
            + ", ".join(sorted(invalid_string_types))
        )
    defaults = OperatorTrainingOptions()
    options = OperatorTrainingOptions(
        epochs=value.get("epochs", defaults.epochs),
        augmentations_per_image=value.get(
            "augmentations_per_image", defaults.augmentations_per_image
        ),
        batch=value.get("batch", defaults.batch),
        imgsz=value.get("imgsz", defaults.imgsz),
        position_training_mode=value.get(
            "position_training_mode", defaults.position_training_mode
        ),
        position_activation=value.get(
            "position_activation", defaults.position_activation
        ),
    )
    ranges = {
        "epochs": (options.epochs, 20, 300),
        "augmentations_per_image": (
            options.augmentations_per_image,
            0,
            MAX_OPERATOR_AUGMENTATIONS_PER_IMAGE,
        ),
        "batch": (options.batch, 1, 64),
        "imgsz": (options.imgsz, 320, 1280),
    }
    for name, (setting, minimum, maximum) in ranges.items():
        if not minimum <= setting <= maximum:
            raise OperatorHandoffError(
                f"training_options.{name} must be between {minimum} and {maximum}."
            )
    if options.imgsz % 32 != 0:
        raise OperatorHandoffError(
            "training_options.imgsz must be a multiple of 32."
        )
    if options.position_training_mode not in POSITION_TRAINING_MODES:
        raise OperatorHandoffError(
            "training_options.position_training_mode must be one of: "
            + ", ".join(sorted(POSITION_TRAINING_MODES))
        )
    if options.position_activation not in POSITION_ACTIVATION_MODES:
        raise OperatorHandoffError(
            "training_options.position_activation must be one of: "
            + ", ".join(sorted(POSITION_ACTIVATION_MODES))
        )
    if (
        options.position_training_mode == POSITION_MODE_YOLO_ONLY
        and options.position_activation == POSITION_ACTIVATION_ENABLE_AFTER_GATE
    ):
        raise OperatorHandoffError(
            "YOLO-only retraining cannot enable position detection because "
            "no position gate will run."
        )
    return options


def load_operator_handoff(
    handoff_path: str | Path, *, training_root: str | Path
) -> OperatorHandoff:
    """Load and validate paths/counts from an inference handoff.

    Args:
        handoff_path: JSON file generated by ``yolo11_inference``.
        training_root: Root of this training repository.

    Returns:
        A validated handoff containing exactly one trainable target.

    Raises:
        OperatorHandoffError: If fields, counts, or paths are unsafe or missing.
    """
    path = Path(handoff_path).expanduser().resolve()
    root = Path(training_root).expanduser().resolve()
    if not path.is_file():
        raise OperatorHandoffError(f"Handoff file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperatorHandoffError(f"Unable to read handoff: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") not in {
        1,
        2,
        3,
        4,
        5,
        6,
        7,
    }:
        raise OperatorHandoffError("Unsupported operator handoff schema.")
    schema_version = int(payload.get("schema_version", 0))
    if schema_version >= 6:
        if not str(payload.get("inference_station_data_dir") or "").strip():
            raise OperatorHandoffError(
                "Schema-v6 handoff is missing inference_station_data_dir."
            )
        if not str(payload.get("inference_project_root") or "").strip():
            raise OperatorHandoffError(
                "Schema-v6 handoff is missing inference_project_root."
            )
    job_kind = str(payload.get("job_kind") or JOB_KIND_RETRAIN).strip()
    if job_kind not in JOB_KINDS:
        raise OperatorHandoffError(
            "Handoff job_kind must be one of: " + ", ".join(sorted(JOB_KINDS))
        )
    if job_kind == JOB_KIND_NEW_MODEL and schema_version < 6:
        raise OperatorHandoffError("A new-model job needs a schema-v6 handoff.")
    workspace_paths = (
        _require_schema6_workspace(root) if schema_version >= 6 else None
    )
    training_options = _load_training_options(
        payload.get("training_options"),
        schema_version=schema_version,
    )

    data_root = Path(str(payload.get("data_root") or "")).resolve()
    allowed_data_root = (
        workspace_paths.training_data.resolve()
        if workspace_paths is not None
        else (root / "data").resolve()
    )
    if not data_root.is_relative_to(allowed_data_root):
        raise OperatorHandoffError(
            f"Handoff data root is outside training data: {data_root}"
        )
    if not data_root.is_dir():
        raise OperatorHandoffError(f"Handoff data root not found: {data_root}")
    job_id = str(payload.get("job_id") or "").strip()
    status_path: Path | None = None
    if schema_version >= 3:
        _validate_segment(job_id, "job_id")
        expected_job_dir = (data_root / ".operator_handoff" / "jobs" / job_id).resolve()
        if path != expected_job_dir / "handoff.json":
            raise OperatorHandoffError(
                "Job handoff path does not match its immutable job_id."
            )
        status_path = Path(str(payload.get("status_path") or "")).resolve()
        if status_path != expected_job_dir / "status.json":
            raise OperatorHandoffError("Invalid operator job status path.")
    models_value = str(payload.get("inference_models_dir") or "").strip()
    if not models_value:
        raise OperatorHandoffError("Inference models directory is missing.")
    models_dir = Path(models_value).resolve()
    if not models_dir.is_dir():
        raise OperatorHandoffError(
            f"Inference models directory not found: {models_dir}"
        )
    station_data_value = str(
        payload.get("inference_station_data_dir") or ""
    ).strip()
    project_root_value = str(payload.get("inference_project_root") or "").strip()
    station_data_dir = (
        Path(station_data_value).resolve() if station_data_value else None
    )
    if station_data_dir is not None and not station_data_dir.is_dir():
        raise OperatorHandoffError(
            f"Inference station data directory not found: {station_data_dir}"
        )
    inference_project_root = (
        Path(project_root_value).resolve() if project_root_value else None
    )
    if inference_project_root is not None and not inference_project_root.is_dir():
        raise OperatorHandoffError(
            f"Inference project root not found: {inference_project_root}"
        )
    if schema_version >= 6:
        assert workspace_paths is not None
        expected_paths = {
            "training_project": (root, workspace_paths.training_project),
            "inference_models_dir": (
                models_dir,
                workspace_paths.inference_models,
            ),
            "inference_station_data_dir": (
                station_data_dir,
                workspace_paths.station_data,
            ),
            "inference_project_root": (
                inference_project_root,
                workspace_paths.inference_project,
            ),
        }
        for field_name, (actual_path, expected_path) in expected_paths.items():
            if actual_path != expected_path:
                raise OperatorHandoffError(
                    f"Schema-v6 {field_name} does not match workspace.yaml: "
                    f"expected {expected_path}, got {actual_path}"
                )
    targets_value = payload.get("targets")
    if not isinstance(targets_value, list):
        raise OperatorHandoffError("Handoff targets must be a list.")

    targets: list[OperatorTarget] = []
    for raw in targets_value:
        if not isinstance(raw, dict):
            continue
        product = str(raw.get("product") or "").strip()
        area = str(raw.get("area") or "").strip()
        dataset_root = Path(str(raw.get("dataset_root") or "")).resolve()
        try:
            ready_count = int(raw.get("ready_count", 0))
            pending_count = int(raw.get("pending_count", 0))
            total_ready_count = int(raw.get("total_ready_count", ready_count))
        except (TypeError, ValueError) as exc:
            raise OperatorHandoffError("Invalid target counts in handoff.") from exc
        if not product or not area:
            raise OperatorHandoffError("Handoff product and area are required.")
        _validate_segment(product, "product")
        _validate_segment(area, "area")
        if ready_count < 0 or pending_count < 0 or total_ready_count < 0:
            raise OperatorHandoffError("Handoff counts cannot be negative.")
        if not dataset_root.is_relative_to(data_root):
            raise OperatorHandoffError(
                f"Target dataset is outside handoff data root: {dataset_root}"
            )
        expected_dataset_root = (data_root / product / area).resolve()
        if dataset_root != expected_dataset_root:
            raise OperatorHandoffError(
                "Target dataset does not match product/area: "
                f"expected {expected_dataset_root}, got {dataset_root}"
            )
        if total_ready_count > 0:
            required_paths = (
                dataset_root / "raw" / "images",
                dataset_root / "raw" / "labels",
                dataset_root / "metadata" / "review_dataset_manifest.csv",
            )
            missing = [str(item) for item in required_paths[:2] if not item.is_dir()]
            if not required_paths[2].is_file():
                missing.append(str(required_paths[2]))
            if missing:
                raise OperatorHandoffError(
                    "Trainable dataset is incomplete: " + ", ".join(missing)
                )
        sample_ids = _string_tuple(raw.get("sample_ids"))
        pending_sample_ids = _string_tuple(raw.get("pending_sample_ids"))
        if schema_version >= 3:
            ready_manifest = dataset_root / "metadata" / "review_dataset_manifest.csv"
            ready_ids = _manifest_sample_ids(ready_manifest)
            pending_ids = _manifest_sample_ids(
                dataset_root / "review_pending" / "manifest.csv"
            )
            job_ids = set(sample_ids)
            expected_pending_ids = set(pending_sample_ids)
            overlapping_ids = job_ids & ready_ids & pending_ids
            if overlapping_ids:
                preview = ", ".join(sorted(overlapping_ids)[:5])
                raise OperatorHandoffError(
                    "Handoff samples exist in both ready and pending "
                    f"manifests: {preview}"
                )
            unexpected_pending_ids = (job_ids - expected_pending_ids) & pending_ids
            if unexpected_pending_ids:
                preview = ", ".join(sorted(unexpected_pending_ids)[:5])
                raise OperatorHandoffError(
                    f"Handoff ready samples unexpectedly moved to pending: {preview}"
                )
            missing_ids = job_ids - ready_ids - pending_ids
            if missing_ids:
                preview = ", ".join(sorted(missing_ids)[:5])
                raise OperatorHandoffError(
                    "Handoff samples are missing from both ready and pending "
                    f"manifests: {preview}"
                )
            pending_count = len(expected_pending_ids & pending_ids)
            ready_count = len(job_ids & ready_ids)
            total_ready_count = _csv_row_count(ready_manifest)
        class_names_value = raw.get("class_names")
        class_names = (
            tuple(str(name) for name in class_names_value)
            if isinstance(class_names_value, list)
            else ()
        )
        observed_value = raw.get("observed_class_map")
        observed: list[tuple[int, str]] = []
        if isinstance(observed_value, dict):
            try:
                observed = sorted(
                    (int(class_id), str(class_name))
                    for class_id, class_name in observed_value.items()
                )
            except (TypeError, ValueError) as exc:
                raise OperatorHandoffError(
                    "Invalid observed class mapping in handoff."
                ) from exc
        contract_required = bool(raw.get("class_contract_required", False))
        if contract_required and not (class_names or observed):
            raise OperatorHandoffError("Required class contract is missing.")
        if class_names:
            if any(not name.strip() for name in class_names):
                raise OperatorHandoffError("Class names must not be empty.")
            if len(set(class_names)) != len(class_names):
                raise OperatorHandoffError("Class names must be unique and ordered.")
            expected_schema_hash = _class_schema_hash(class_names)
            actual_schema_hash = str(raw.get("class_schema_hash") or "").strip()
            if schema_version >= 3 and actual_schema_hash != expected_schema_hash:
                raise OperatorHandoffError(
                    "Class contract checksum does not match the ordered class names."
                )
        if schema_version >= 3 and pending_count > 0 and not class_names:
            raise OperatorHandoffError(
                "Pending annotations require the complete ordered class contract."
            )
        station_rules = None
        if raw.get("station_rules") is not None:
            try:
                station_rules = parse_station_rules(raw["station_rules"])
            except ValueError as exc:
                raise OperatorHandoffError(
                    f"Invalid station_rules for {product}/{area}: {exc}"
                ) from exc
        targets.append(
            OperatorTarget(
                product=product,
                area=area,
                dataset_root=dataset_root,
                ready_count=ready_count,
                pending_count=pending_count,
                total_ready_count=total_ready_count,
                class_names=class_names,
                observed_class_map=tuple(observed),
                class_schema_hash=str(raw.get("class_schema_hash") or ""),
                class_contract_required=contract_required,
                sample_ids=sample_ids,
                pending_sample_ids=pending_sample_ids,
                station_rules=station_rules,
            )
        )
    try:
        ready_count = int(payload.get("ready_count", 0))
        pending_count = int(payload.get("pending_count", 0))
    except (TypeError, ValueError) as exc:
        raise OperatorHandoffError("Invalid handoff totals.") from exc
    if ready_count < 0 or pending_count < 0:
        raise OperatorHandoffError("Handoff totals cannot be negative.")
    if schema_version >= 3:
        pending_count = sum(target.pending_count for target in targets)
        ready_count = sum(target.ready_count for target in targets)
    handoff = OperatorHandoff(
        path=path,
        data_root=data_root,
        inference_models_dir=models_dir,
        inference_station_data_dir=station_data_dir,
        inference_project_root=inference_project_root,
        ready_count=ready_count,
        pending_count=pending_count,
        targets=tuple(targets),
        job_id=job_id,
        status_path=status_path,
        training_options=training_options,
        schema_version=schema_version,
        job_kind=job_kind,
    )
    selected = handoff.selected_target
    if handoff.is_new_model:
        # Labelled in the inference GUI before submission: there is nothing
        # for this side's annotation step to wait for, and no model whose
        # class order could be borrowed.
        if selected.pending_count:
            raise OperatorHandoffError(
                "A new-model job must be fully labelled before it is submitted."
            )
        if not selected.class_names:
            raise OperatorHandoffError(
                "A new-model job needs its ordered class names."
            )
    return handoff


def materialize_job_dataset_snapshot(handoff: OperatorHandoff) -> OperatorHandoff:
    """Create and return a job-scoped immutable copy of the raw dataset.

    Args:
        handoff: Validated schema-v3 operator handoff after annotation completes.

    Returns:
        A copy of the handoff whose selected target points at the job snapshot.

    Raises:
        OperatorHandoffError: If the source dataset is incomplete or copying fails.
    """
    if not handoff.job_id:
        return handoff
    target = handoff.selected_target
    if target.pending_count:
        raise OperatorHandoffError("Pending annotations must be completed first.")
    job_dir = handoff.path.parent.resolve()
    expected_job_dir = (
        handoff.data_root / ".operator_handoff" / "jobs" / handoff.job_id
    ).resolve()
    if job_dir != expected_job_dir:
        raise OperatorHandoffError("Unsafe operator job directory.")

    snapshot_container = job_dir / "dataset"
    snapshot_root = snapshot_container / target.product / target.area
    snapshot_manifest = job_dir / "dataset_snapshot.json"
    if _snapshot_is_complete(snapshot_root, snapshot_manifest):
        return _handoff_with_snapshot(handoff, target, snapshot_root)

    staging = job_dir / f".dataset.tmp-{os.getpid()}-{time.time_ns()}"
    try:
        if snapshot_container.exists():
            shutil.rmtree(snapshot_container)
        staging_root = staging / target.product / target.area
        source_images = target.dataset_root / "raw" / "images"
        source_labels = target.dataset_root / "raw" / "labels"
        source_manifest = (
            target.dataset_root / "metadata" / "review_dataset_manifest.csv"
        )
        if not source_images.is_dir() or not source_labels.is_dir():
            raise OperatorHandoffError("Raw training images or labels are missing.")
        if not source_manifest.is_file():
            raise OperatorHandoffError("Review dataset manifest is missing.")

        image_count = _copy_directory_files(
            source_images, staging_root / "raw" / "images"
        )
        label_count = _copy_directory_files(
            source_labels, staging_root / "raw" / "labels"
        )
        legacy_image_count = _copy_legacy_raw_pairs(
            handoff,
            target,
            staging_root / "raw" / "images",
            staging_root / "raw" / "labels",
        )
        image_count += legacy_image_count
        label_count += legacy_image_count
        if image_count <= 0:
            raise OperatorHandoffError("No training images are available for snapshot.")
        metadata_dir = staging_root / "metadata"
        metadata_dir.mkdir(parents=True, exist_ok=True)
        staging_manifest = metadata_dir / source_manifest.name
        shutil.copy2(source_manifest, staging_manifest)

        analysis = analyze_operator_dataset(
            staging_root / "raw" / "images",
            staging_root / "raw" / "labels",
            staging_manifest,
            product=target.product,
            area=target.area,
        )
        if analysis.conflicts:
            conflict_report = analysis_payload(
                analysis,
                scope=f"job:{handoff.job_id}",
            )
            report_path = write_conflict_report_atomic(
                job_dir / "dataset_conflict_report.json",
                conflict_report,
            )
            conflict_error = OperatorDatasetConflictError(analysis)
            raise OperatorHandoffError(
                f"{conflict_error} Conflict report: {report_path}"
            )

        deduplication_audit_path: Path | None = None
        if analysis.selections:
            for excluded in analysis.excluded_image_paths:
                excluded.unlink(missing_ok=True)
            for excluded in analysis.excluded_label_paths:
                excluded.unlink(missing_ok=True)
            excluded_ids = {
                item.excluded_sample for item in analysis.selections
            }
            filter_manifest_rows(
                source_manifest,
                staging_manifest,
                excluded_ids,
                excluded_output_image_names={
                    path.name for path in analysis.excluded_image_paths
                },
            )
            deduplication_audit_path = write_conflict_report_atomic(
                job_dir / "dataset_deduplication_audit.json",
                analysis_payload(
                    analysis,
                    scope=f"job:{handoff.job_id}",
                    repair_mode="new_snapshot_canonical_selection",
                ),
            )

        image_count = _directory_file_count(staging_root / "raw" / "images")
        label_count = _directory_file_count(staging_root / "raw" / "labels")
        staging.replace(snapshot_container)
        _write_json_atomic(
            snapshot_manifest,
            {
                "schema_version": 2,
                "job_id": handoff.job_id,
                "product": target.product,
                "area": target.area,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "source_dataset_root": str(target.dataset_root),
                "snapshot_dataset_root": str(snapshot_root),
                "image_count": image_count,
                "label_count": label_count,
                "legacy_image_count": legacy_image_count,
                "canonical_selection_count": len(analysis.selections),
                "deduplication_audit_path": str(deduplication_audit_path or ""),
            },
        )
    except OperatorHandoffError:
        raise
    except (OSError, shutil.Error, ValueError) as exc:
        raise OperatorHandoffError(f"Unable to create dataset snapshot: {exc}") from exc
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    return _handoff_with_snapshot(handoff, target, snapshot_root)


def _configure_operator_yolo_augmentation(
    config: dict[str, Any],
    target: OperatorTarget,
    options: OperatorTrainingOptions,
) -> tuple[Path, Path]:
    """Route one immutable job snapshot through color-safe YOLO augmentation."""
    raw_images = target.dataset_root / "raw" / "images"
    raw_labels = target.dataset_root / "raw" / "labels"
    processed_images = target.dataset_root / "processed" / "images"
    processed_labels = target.dataset_root / "processed" / "labels"
    augmentation_cfg = config.setdefault("yolo_augmentation", {})
    augmentation_cfg.setdefault("input", {}).update(
        {"image_dir": str(raw_images), "label_dir": str(raw_labels)}
    )
    augmentation_cfg.setdefault("output", {}).update(
        {"image_dir": str(processed_images), "label_dir": str(processed_labels)}
    )
    try:
        apply_colour_safe_augmentation(
            augmentation_cfg,
            imgsz=options.imgsz,
            augmentations_per_image=options.augmentations_per_image,
        )
    except ValueError as exc:
        raise OperatorHandoffError(str(exc)) from exc
    return processed_images, processed_labels


def _find_incomplete_job_checkpoint(
    handoff: OperatorHandoff,
    *,
    configured_epochs: int,
) -> OperatorResumeCheckpoint | None:
    """Find an incomplete YOLO run whose data.yaml belongs to this job snapshot."""
    target = handoff.selected_target
    expected_data_yaml = (target.dataset_root / "split" / "data.yaml").resolve()
    runs_root = (
        _training_runs_root(handoff) / target.product / target.area
    ).resolve()
    if not runs_root.is_dir():
        return None

    candidates: list[tuple[int, int, OperatorResumeCheckpoint]] = []
    completed_run_timestamps: list[int] = []
    for run_dir in runs_root.iterdir():
        if not run_dir.is_dir():
            continue
        checkpoint = run_dir / "weights" / "last.pt"
        native_checkpoint = run_dir / "weights" / "last.resume.pt"
        args_path = run_dir / "args.yaml"
        results_path = run_dir / "results.csv"
        if not checkpoint.is_file() or not args_path.is_file() or not results_path.is_file():
            continue
        try:
            training_args = yaml.safe_load(
                args_path.read_text(encoding="utf-8")
            ) or {}
            source_data = Path(str(training_args.get("data") or "")).resolve()
            total_epochs = int(training_args.get("epochs") or 0)
            with results_path.open("r", encoding="utf-8-sig", newline="") as handle:
                completed_epochs = max(
                    (
                        int(float(str(row.get("epoch") or "0")))
                        for row in csv.DictReader(handle)
                    ),
                    default=0,
                )
            completed_before_run = 0
            lineage_path = run_dir / "operator_resume_lineage.json"
            if lineage_path.is_file():
                lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
                lineage_data = Path(str(lineage.get("data_yaml") or "")).resolve()
                lineage_total = int(lineage.get("requested_total_epochs") or 0)
                if (
                    lineage_data != expected_data_yaml
                    or lineage_total != configured_epochs
                ):
                    continue
                completed_before_run = int(
                    lineage.get("completed_before_run") or 0
                )
        except (OSError, UnicodeDecodeError, yaml.YAMLError, TypeError, ValueError):
            continue
        effective_completed = completed_before_run + completed_epochs
        if (
            source_data != expected_data_yaml
            or (
                not (run_dir / "operator_resume_lineage.json").is_file()
                and total_epochs != configured_epochs
            )
            or effective_completed <= 0
            or effective_completed >= configured_epochs
        ):
            continue
        completion_metadata = run_dir / "last_run_metadata.json"
        if completion_metadata.is_file():
            completed_run_timestamps.append(completion_metadata.stat().st_mtime_ns)
            continue
        selected_checkpoint = (
            native_checkpoint if native_checkpoint.is_file() else checkpoint
        )
        resume = OperatorResumeCheckpoint(
            path=selected_checkpoint.resolve(),
            completed_epochs=effective_completed,
            completed_before_run=completed_before_run,
            native_resume=native_checkpoint.is_file(),
        )
        candidates.append(
            (
                effective_completed,
                selected_checkpoint.stat().st_mtime_ns,
                resume,
            )
        )
    if completed_run_timestamps and (
        not candidates
        or max(completed_run_timestamps) >= max(item[1] for item in candidates)
    ):
        return None
    if not candidates:
        return None
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def _find_completed_job_checkpoint(
    handoff: OperatorHandoff,
    *,
    configured_epochs: int,
) -> Path | None:
    """Find the newest successfully finalized run for this exact job snapshot."""
    target = handoff.selected_target
    expected_data_yaml = (target.dataset_root / "split" / "data.yaml").resolve()
    runs_root = (
        _training_runs_root(handoff) / target.product / target.area
    ).resolve()
    if not runs_root.is_dir():
        return None

    completed: list[tuple[int, Path]] = []
    for run_dir in runs_root.iterdir():
        args_path = run_dir / "args.yaml"
        metadata_path = run_dir / "last_run_metadata.json"
        checkpoint = run_dir / "weights" / "best.pt"
        if not (
            run_dir.is_dir()
            and args_path.is_file()
            and metadata_path.is_file()
            and checkpoint.is_file()
        ):
            continue
        try:
            training_args = yaml.safe_load(
                args_path.read_text(encoding="utf-8")
            ) or {}
            source_data = Path(str(training_args.get("data") or "")).resolve()
            lineage_path = run_dir / "operator_resume_lineage.json"
            if lineage_path.is_file():
                lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
                requested_epochs = int(
                    lineage.get("requested_total_epochs") or 0
                )
                lineage_data = Path(str(lineage.get("data_yaml") or "")).resolve()
            else:
                requested_epochs = int(training_args.get("epochs") or 0)
                lineage_data = source_data
        except (
            OSError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            yaml.YAMLError,
            TypeError,
            ValueError,
        ):
            continue
        if (
            source_data == expected_data_yaml
            and lineage_data == expected_data_yaml
            and requested_epochs == configured_epochs
        ):
            completed.append(
                (metadata_path.stat().st_mtime_ns, checkpoint.resolve())
            )
    if not completed:
        return None
    return max(completed, key=lambda item: item[0])[1]


def apply_handoff_to_config(
    config: dict[str, Any], handoff: OperatorHandoff
) -> dict[str, Any]:
    """Return an in-memory config prepared for safe train-and-deploy.

    Args:
        config: Base pipeline configuration selected for the product.
        handoff: Validated operator handoff.

    Returns:
        A deep-copied configuration with dataset readiness and deployment set.
    """
    updated = copy.deepcopy(config)
    target = handoff.selected_target
    position_goldens = _summarize_position_golden_samples(target)
    station_position_enabled = _station_position_enabled(handoff)
    position_validation_required = (
        _resolve_new_model_position_requirement(station_position_enabled)
        if handoff.is_new_model
        else _resolve_position_validation_requirement(
            handoff,
            station_position_enabled=station_position_enabled,
            goldens=position_goldens,
        )
    )
    updated["operator_handoff"] = {
        "enabled": True,
        "dataset_root": str(target.dataset_root),
        "source_stage": "raw",
        # The immutable review snapshot is the augmentation source, while the
        # splitter must consume the generated variants plus copied originals.
        "split_source_stage": "processed",
        # Carried so the training run can name the job it came from. Without
        # this the job identity stops at the GUI, leaving a deployed model
        # unable to point back at the batch of photos that produced it.
        "job_id": handoff.job_id,
    }
    augmented_images, augmented_labels = _configure_operator_yolo_augmentation(
        updated,
        target,
        handoff.training_options,
    )
    split_cfg = updated.setdefault("train_test_split", {})
    split_cfg.setdefault("input", {}).update(
        {
            "image_dir": str(augmented_images),
            "label_dir": str(augmented_labels),
        }
    )
    split_cfg.setdefault("output", {})["output_dir"] = str(
        target.dataset_root / "split"
    )
    configured_group_minimums = split_cfg.get("minimum_source_groups", {})
    if not isinstance(configured_group_minimums, dict):
        configured_group_minimums = {}
    split_cfg["minimum_source_groups"] = {
        "val": max(int(configured_group_minimums.get("val", 0)), 5),
        "test": max(int(configured_group_minimums.get("test", 0)), 10),
    }
    # Position goldens are evaluation evidence and must never leak into the
    # optimizer. Other submitted corrections are guaranteed to reach train.
    forced_test_sample_ids = (
        set(position_goldens.all_sample_ids)
        if position_validation_required
        else set()
    )
    # A new model's images are all of its evidence: forcing them into train
    # would leave nothing to validate or test it on.
    split_cfg["force_train_sample_ids"] = (
        []
        if handoff.is_new_model
        else sorted(set(target.sample_ids) - forced_test_sample_ids)
    )
    split_cfg["force_test_sample_ids"] = sorted(forced_test_sample_ids)
    training_cfg = updated.setdefault("yolo_training", {})
    configured_names = training_cfg.get("class_names") or []
    if handoff.is_new_model:
        # The engineer named these classes for this model; a product
        # pipeline's list belongs to the model it replaces, not this one.
        training_cfg["class_names"] = list(target.class_names)
    elif target.class_names:
        # The station's deployed model is the class contract. The pipeline
        # presets list Cable1's colours, which made every other product's
        # retrain refuse here (GAP-21); the labels are still checked against
        # this contract when the handoff loads.
        training_cfg["class_names"] = list(target.class_names)
    elif target.observed_class_map:
        if not isinstance(configured_names, list) or not configured_names:
            raise OperatorHandoffError(
                "Training class_names are required to validate legacy detections."
            )
        for class_id, class_name in target.observed_class_map:
            if (
                class_id >= len(configured_names)
                or str(configured_names[class_id]) != class_name
            ):
                raise OperatorHandoffError(
                    "Training class mapping does not match inference: "
                    f"id {class_id} must be {class_name!r}."
                )
    training_cfg["dataset_dir"] = str(target.dataset_root / "split")
    try:
        corrected_ids = corrected_sample_ids(handoff.path)
    except PendingAnnotationError as exc:
        raise OperatorHandoffError(str(exc)) from exc
    feedback_summary = _summarize_operator_feedback(target, corrected_ids)
    feedback_summary["position_golden_count"] = len(
        position_goldens.all_sample_ids
    )
    feedback_summary["position_golden_ok_count"] = len(
        position_goldens.ok_sample_ids
    )
    feedback_summary["position_golden_ng_count"] = len(
        position_goldens.ng_sample_ids
    )
    updated["operator_feedback"] = feedback_summary
    configured_epochs = handoff.training_options.epochs
    deployed_training_weight: Path | None = None
    if handoff.is_new_model:
        # Not a continuation: no review feedback to be actionable, and the
        # deployed weights are exactly what this job does not start from.
        training_cfg["model"] = NEW_MODEL_BASE_WEIGHTS
        apply_fresh_training(
            training_cfg,
            epochs=configured_epochs,
            batch=handoff.training_options.batch,
            imgsz=handoff.training_options.imgsz,
        )
    else:
        eligibility_issues: list[str] = []
        if (
            feedback_summary["submitted_count"] > 0
            and feedback_summary["actionable_count"] == 0
            and feedback_summary["unknown_count"] == 0
        ):
            eligibility_issues.append("operator_feedback_not_actionable")
        try:
            deployed_training_weight = find_deployed_training_weight(handoff)
        except OperatorHandoffError as exc:
            deployed_training_weight = None
            eligibility_issues.append(str(exc))
        if eligibility_issues:
            raise OperatorHandoffError(
                "operator_training_preflight_failed: " + " | ".join(eligibility_issues)
            )
        if deployed_training_weight is not None:
            training_cfg["model"] = str(deployed_training_weight)
        apply_finetune_training(
            training_cfg,
            epochs=configured_epochs,
            batch=handoff.training_options.batch,
            imgsz=handoff.training_options.imgsz,
        )
    completed_checkpoint = _find_completed_job_checkpoint(
        handoff,
        configured_epochs=configured_epochs,
    )
    resume_checkpoint = _find_incomplete_job_checkpoint(
        handoff,
        configured_epochs=configured_epochs,
    ) if completed_checkpoint is None else None
    if completed_checkpoint is not None:
        training_cfg["completed_job_checkpoint"] = str(completed_checkpoint)
        for key in (
            "resume_checkpoint",
            "resume_completed_epochs",
            "resume_completed_before_run",
            "resume_native",
        ):
            training_cfg.pop(key, None)
    elif resume_checkpoint is not None:
        training_cfg.pop("completed_job_checkpoint", None)
        training_cfg.update(
            {
                "resume_checkpoint": str(resume_checkpoint.path),
                "resume_completed_epochs": resume_checkpoint.completed_epochs,
                "resume_completed_before_run": (
                    resume_checkpoint.completed_before_run
                ),
                "resume_native": resume_checkpoint.native_resume,
            }
        )
    else:
        training_cfg.pop("completed_job_checkpoint", None)
        for key in (
            "resume_checkpoint",
            "resume_completed_epochs",
            "resume_completed_before_run",
            "resume_native",
        ):
            training_cfg.pop(key, None)
    position_cfg = training_cfg.setdefault("position_validation", {})
    position_cfg.update(
        {
            "enabled": position_validation_required,
            "auto_generate": True,
            "calibration_source": "labels",
            "calibration_min_samples": max(
                int(position_cfg.get("calibration_min_samples", 0)),
                OPERATOR_MIN_IMAGES_PER_SPLIT[0][1],
            ),
            "calibration_require_all_classes": True,
            "calibration_exclude_augmented": True,
        }
    )
    position_gate_cfg = position_cfg.setdefault("gate", {})
    position_gate_cfg.update(
        {
            "enabled": position_validation_required,
            "min_ok_samples": max(
                int(position_gate_cfg.get("min_ok_samples", 0)),
                OPERATOR_MIN_IMAGES_PER_SPLIT[2][1],
            ),
            "max_ok_false_reject_rate": min(
                float(
                    position_gate_cfg.get(
                        "max_ok_false_reject_rate",
                        0.0,
                    )
                ),
                0.005,
            ),
            "min_ng_samples": max(
                int(position_gate_cfg.get("min_ng_samples", 0)),
                0,
            ),
            "min_ng_recall": max(
                float(position_gate_cfg.get("min_ng_recall", 0.0)),
                0.0,
            ),
            "require_baseline": bool(
                position_gate_cfg.get("require_baseline", False)
            ),
            "max_ok_false_reject_regression": min(
                float(
                    position_gate_cfg.get(
                        "max_ok_false_reject_regression",
                        0.0,
                    )
                ),
                0.01,
            ),
            "max_ng_recall_regression": min(
                float(
                    position_gate_cfg.get(
                        "max_ng_recall_regression",
                        0.0,
                    )
                ),
                0.01,
            ),
            "require_disjoint_calibration": True,
        }
    )
    deploy_cfg = training_cfg.setdefault("deploy", {})
    deploy_cfg.update(
        {
            "enabled": True,
            "inference_models_dir": str(handoff.inference_models_dir),
            "inference_project_root": str(
                handoff.inference_project_root
                if handoff.inference_project_root is not None
                else handoff.inference_models_dir.parent
            ),
            "color_revisions_root": str(
                (
                    handoff.inference_station_data_dir
                    if handoff.inference_station_data_dir is not None
                    else handoff.inference_models_dir.parent
                )
                / ".color_revisions"
            ),
            "product": target.product,
            "area": target.area,
            "version": "auto",
            "preserve_station_settings": True,
            "position_activation": (
                "enable"
                if handoff.training_options.position_activation
                == POSITION_ACTIVATION_ENABLE_AFTER_GATE
                else "preserve"
            ),
            "position_contract_policy": _position_contract_policy(
                handoff,
                position_validation_required=position_validation_required,
                station_position_enabled=station_position_enabled,
            ),
            "runtime_pair_verification": {
                "enabled": True,
                "rtol": 0.001,
                "atol": 0.001,
            },
            "force": False,
        }
    )
    station_data_dir = (
        handoff.inference_station_data_dir
        if handoff.inference_station_data_dir is not None
        else handoff.inference_models_dir.parent
    )
    acceptance_root = (
        station_data_dir
        / "acceptance"
        / target.product
        / target.area
    )
    acceptance_gate = _resolve_model_acceptance_gate(
        acceptance_root,
        # A product the station has never inspected has no acceptance set
        # yet; when one exists, a new model is held to it like any other.
        required=handoff.schema_version >= 6
        and not (handoff.is_new_model and not acceptance_root.is_dir()),
    )
    deploy_cfg["acceptance_gate"] = acceptance_gate
    deploy_cfg["operator_job"] = True
    if target.station_rules is not None:
        deploy_cfg["station_rules"] = target.station_rules.to_deploy()
    elif _station_config_exists(handoff):
        # Without the rules the line runs, deployment would rebuild the
        # station's inspection rules from this repo's Cable1 presets.
        raise OperatorHandoffError(
            "station_rules_missing: the station already runs "
            f"{target.product}/{target.area}, but this handoff carries no "
            "production rules. Submit the job again from the current inference GUI."
        )
    # Operator retraining always publishes the portable CPU runtime.  These
    # assignments intentionally override legacy presets that still point the
    # generated inference config at best.pt.
    export_onnx_cfg = training_cfg.setdefault("export_onnx", {})
    export_onnx_cfg.update({"enabled": True, "weights_name": "best.pt"})
    export_detection_cfg = training_cfg.setdefault("export_detection_config", {})
    export_detection_cfg.update({"enabled": True, "weights_name": "best.onnx"})
    if handoff.is_new_model and station_position_enabled is None and not _station_config_exists(handoff):
        _configure_new_product_runtime(export_detection_cfg, target)
    readiness_cfg = updated.setdefault("dataset_readiness", {})
    configured_split_minimums = readiness_cfg.get("min_images_per_split", {})
    if not isinstance(configured_split_minimums, dict):
        configured_split_minimums = {}
    readiness_cfg.update(
        {
            "enabled": True,
            "review_manifest": str(
                target.dataset_root / "metadata" / "review_dataset_manifest.csv"
            ),
            "require_review_manifest": True,
            "min_instances_per_class": max(
                int(readiness_cfg.get("min_instances_per_class", 0)),
                OPERATOR_MIN_INSTANCES_PER_CLASS,
            ),
            "min_train_instances_per_class": max(
                int(readiness_cfg.get("min_train_instances_per_class", 0)),
                OPERATOR_MIN_TRAIN_INSTANCES_PER_CLASS,
            ),
            "min_test_instances_per_class": max(
                int(readiness_cfg.get("min_test_instances_per_class", 0)),
                OPERATOR_MIN_TEST_INSTANCES_PER_CLASS,
            ),
            "min_images_per_split": {
                split: max(int(configured_split_minimums.get(split, 0)), minimum)
                for split, minimum in OPERATOR_MIN_IMAGES_PER_SPLIT
            },
        }
    )
    # Keep QC evidence station-scoped. Path resolution replaces this placeholder
    # with runs/<product>/<area>/quality/qc_summary.json before execution.
    updated.setdefault("qc_summary", {}).setdefault(
        "output_path", "./runs/project/quality/qc_summary.json"
    )
    evaluation_cfg = updated.setdefault("yolo_evaluation", {})
    export_cfg = training_cfg.get("export_detection_config", {}) or {}
    # Evaluate at the confidence the line runs at when the station says so.
    rules_config = (
        target.station_rules.config if target.station_rules is not None else {}
    )
    confidence_source = rules_config if "conf_thres" in rules_config else export_cfg
    production_confidence = float(
        confidence_source.get("conf_thres", DEFAULT_PRODUCTION_CONFIDENCE)
    )
    if not 0.0 <= production_confidence <= 1.0:
        raise OperatorHandoffError(
            "Production confidence threshold must be between 0 and 1."
        )
    evaluation_cfg.update(
        {
            "split": "test",
            "conf": production_confidence,
            "imgsz": handoff.training_options.imgsz,
        }
    )
    gate_cfg = evaluation_cfg.setdefault("gate", {})
    baseline_weights = find_deployed_runtime_weight(handoff)
    if baseline_weights is None:
        baseline_weights = deployed_training_weight
    # A new model for a product the station already runs must still beat the
    # model it would replace, on its own test images; a product with nothing
    # deployed has no champion, so only the absolute floors apply.
    compare_with_baseline = baseline_weights is not None or not handoff.is_new_model
    if baseline_weights is None and not handoff.is_new_model:
        raise OperatorHandoffError(
            "The currently deployed model is unavailable for challenger comparison."
        )
    if not compare_with_baseline:
        gate_cfg.pop("baseline_weights", None)
        gate_cfg.pop("baseline_manifest", None)
    gate_cfg.update(
        {
            "enabled": True,
            "require_metrics": True,
            "require_baseline": compare_with_baseline,
            "compare_on_same_dataset": compare_with_baseline,
            "min_precision": min(
                1.0,
                max(
                    float(gate_cfg.get("min_precision", 0.0)),
                    OPERATOR_MIN_PRECISION,
                ),
            ),
            "min_recall": min(
                1.0,
                max(float(gate_cfg.get("min_recall", 0.0)), OPERATOR_MIN_RECALL),
            ),
            "min_map50": min(
                1.0,
                max(float(gate_cfg.get("min_map50", 0.0)), OPERATOR_MIN_MAP50),
            ),
            "min_map50_95": min(
                1.0,
                max(
                    float(gate_cfg.get("min_map50_95", 0.0)),
                    OPERATOR_MIN_MAP50_95,
                ),
            ),
            "max_regression": max(
                0.0,
                min(
                    float(
                        gate_cfg.get("max_regression", OPERATOR_MAX_METRIC_REGRESSION)
                    ),
                    OPERATOR_MAX_METRIC_REGRESSION,
                ),
            ),
        }
    )
    if compare_with_baseline:
        gate_cfg["baseline_weights"] = str(baseline_weights)
        gate_cfg["baseline_manifest"] = str(
            handoff.inference_models_dir
            / target.product
            / target.area
            / "yolo"
            / "deployment_manifest.yaml"
        )
    return updated


def _training_runs_root(handoff: OperatorHandoff) -> Path:
    """Where this job's training runs live: ``<training project>/runs``.

    A retrain's data root is the training data folder itself, so its parent is
    the project the trainer runs in. A new-model job's data root is its own
    folder two levels inside it (``new_models/<job_id>``); deriving from that
    put the lookup in ``data/new_models/runs``, where no run ever is, and every
    retry of an interrupted new model trained again from scratch.
    """
    training_data = handoff.data_root.parent.parent if handoff.is_new_model else handoff.data_root
    return training_data.parent / "runs"


def _station_config_exists(handoff: OperatorHandoff) -> bool:
    target = handoff.selected_target
    return (
        handoff.inference_models_dir / target.product / target.area / "yolo" / "config.yaml"
    ).is_file()


def _configure_new_product_runtime(export_cfg: dict[str, Any], target: OperatorTarget) -> None:
    """The first runtime config of a product the station has never run.

    The pipeline presets describe Cable1: its expected wires, their order and
    a colour check against station-measured statistics. A new product would
    inherit all three, fail every part on someone else's sequence, and be
    refused at deploy because training colour statistics cannot stand in for
    a station baseline. So it gets what its own labels can tell: the classes
    and how many of each a typical image holds, checked by count only. Order
    and colour are set up on the station afterwards (Engineering Manual §6).
    """
    items = _typical_items(target.dataset_root / "raw" / "labels", target.class_names)
    export_cfg["current_product"] = target.product
    export_cfg["area"] = target.area
    export_cfg["expected_items"] = {target.product: {target.area: items or list(target.class_names)}}
    export_cfg["pipeline"] = ["count_check", "save_results"]
    export_cfg["steps"] = {"count_check": {"strict": True}}
    export_cfg["enable_color_check"] = False
    export_cfg.pop("color_checker_type", None)
    export_cfg.pop("color_model_path", None)


def _typical_items(label_dir: Path, class_names: tuple[str, ...]) -> list[str]:
    """Each class repeated as often as it most commonly appears in one image."""
    from collections import Counter

    per_class: dict[int, Counter[int]] = {index: Counter() for index in range(len(class_names))}
    for label in sorted(label_dir.glob("*.txt")) if label_dir.is_dir() else []:
        if label.name == "classes.txt":
            continue
        try:
            ids = [int(line.split()[0]) for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        except (OSError, UnicodeDecodeError, ValueError, IndexError):
            continue
        if not ids:
            continue  # a verified-empty image says nothing about a typical one
        counts = Counter(ids)
        for index in per_class:
            per_class[index][counts.get(index, 0)] += 1
    items: list[str] = []
    for index, name in enumerate(class_names):
        if per_class[index]:
            count, _seen = per_class[index].most_common(1)[0]
            items.extend([name] * count)
    return items


def _resolve_new_model_position_requirement(station_position_enabled: bool | None) -> bool:
    """A new model never calibrates position; refuse a station that relies on it.

    Position golden samples come only from the retraining review flow, so a
    station with position detection switched on cannot validate a new model's
    boxes against its rules --- and deploying past that gate is what it exists
    to prevent. Refused before training, not after an hour of it.
    """
    if station_position_enabled is True:
        raise OperatorHandoffError(
            "new_model_preflight_failed: position detection is enabled for this "
            "station. A new model cannot be validated against it; use retraining, "
            "or disable position detection first."
        )
    return False


def _position_contract_policy(
    handoff: OperatorHandoff,
    *,
    position_validation_required: bool,
    station_position_enabled: bool | None,
) -> str:
    """How deploy treats the station's position contract for this job.

    A retrain without validation keeps the station's disabled contract. A new
    model for a station with no contract at all --- a product deployed for the
    first time, or one that never had position rules --- has nothing to
    preserve, and the candidate carries no contract to validate either.
    """
    if position_validation_required:
        return "validate_candidate"
    if handoff.is_new_model and station_position_enabled is None:
        return "validate_candidate"
    return "preserve_disabled_station"


def _resolve_model_acceptance_gate(
    acceptance_root: Path,
    *,
    required: bool = False,
) -> dict[str, Any]:
    """Freeze the latest reviewed acceptance snapshot into this operator job."""
    if not acceptance_root.is_dir():
        if required:
            raise OperatorHandoffError(
                "Required model acceptance data is missing: "
                f"{acceptance_root}"
            )
        return {"enabled": False}
    snapshots_root = acceptance_root / "snapshots"
    if not snapshots_root.is_dir():
        raise OperatorHandoffError(
            f"Acceptance data exists but has no snapshots: {acceptance_root}"
        )
    candidates = sorted(
        (path for path in snapshots_root.iterdir() if path.is_dir()),
        key=lambda path: path.name,
        reverse=True,
    )
    for snapshot_root in candidates:
        manifest_path = snapshot_root / "ground_truth.csv"
        summary_path = snapshot_root / "snapshot.json"
        if not manifest_path.is_file() or not summary_path.is_file():
            continue
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OperatorHandoffError(
                f"Acceptance snapshot cannot be read: {summary_path}: {exc}"
            ) from exc
        if not isinstance(summary, dict):
            raise OperatorHandoffError(
                f"Acceptance snapshot summary is invalid: {summary_path}"
            )
        metrics = summary.get("metrics") or {}
        if not isinstance(metrics, dict):
            raise OperatorHandoffError(
                f"Acceptance snapshot metrics are invalid: {summary_path}"
            )
        verified_manifest_sha256: str | None = None
        if required:
            verified_manifest_sha256 = _validate_required_acceptance_snapshot(
                manifest_path=manifest_path,
                summary_path=summary_path,
                summary=summary,
                metrics=metrics,
            )
        raw_confirmed = summary.get("confirmed_count")
        if raw_confirmed is None:
            raw_confirmed = metrics.get("confirmed", 0)
        try:
            confirmed = int(raw_confirmed)
            false_positives = int(metrics.get("fp", 0))
            false_negatives = int(metrics.get("fn", 0))
        except (TypeError, ValueError) as exc:
            raise OperatorHandoffError(
                f"Acceptance snapshot counts are invalid: {summary_path}"
            ) from exc
        if confirmed <= 0:
            raise OperatorHandoffError(
                f"Acceptance snapshot has no confirmed samples: {summary_path}"
            )
        gate = {
            "enabled": True,
            "dataset_root": str(acceptance_root),
            "snapshot_manifest": str(manifest_path),
            "min_confirmed": confirmed,
            "max_false_positives": false_positives,
            "max_false_negatives": false_negatives,
            "max_regressions": 0,
            "require_all_confirmed": True,
            "require_no_errors": True,
            "timeout_seconds": 1800,
        }
        if verified_manifest_sha256 is not None:
            gate["snapshot_manifest_sha256"] = verified_manifest_sha256
        return gate
    raise OperatorHandoffError(
        f"Acceptance data exists but has no complete snapshot: {snapshots_root}"
    )


def _validate_required_acceptance_snapshot(
    *,
    manifest_path: Path,
    summary_path: Path,
    summary: dict[str, Any],
    metrics: dict[str, Any],
) -> str:
    """Verify schema-v1 acceptance evidence and return its measured digest."""
    if type(summary.get("schema_version")) is not int or summary["schema_version"] != 1:
        raise OperatorHandoffError(
            f"Acceptance snapshot schema is unsupported: {summary_path}"
        )
    snapshot_id = str(summary.get("snapshot_id") or "").strip()
    if snapshot_id != summary_path.parent.name:
        raise OperatorHandoffError(
            f"Acceptance snapshot identity does not match directory: {summary_path}"
        )
    expected_manifest_sha256 = str(summary.get("manifest_sha256") or "").strip()
    try:
        actual_manifest_sha256 = _sha256_file(manifest_path)
    except (OSError, RuntimeError, ValueError) as exc:
        raise OperatorHandoffError(
            f"Acceptance snapshot manifest cannot be hashed: {manifest_path}: {exc}"
        ) from exc
    if expected_manifest_sha256 != actual_manifest_sha256:
        raise OperatorHandoffError(
            f"Acceptance snapshot manifest checksum does not match: {manifest_path}"
        )
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            required_fields = {
                "review_status",
                "expected_verdict",
                "machine_status",
            }
            if not reader.fieldnames or not required_fields.issubset(reader.fieldnames):
                raise OperatorHandoffError(
                    f"Acceptance snapshot manifest schema is invalid: {manifest_path}"
                )
            rows = list(reader)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise OperatorHandoffError(
            f"Acceptance snapshot manifest cannot be read: {manifest_path}: {exc}"
        ) from exc
    record_count = summary.get("record_count")
    if type(record_count) is not int or record_count != len(rows):
        raise OperatorHandoffError(
            f"Acceptance snapshot record_count does not match manifest: {summary_path}"
        )
    confirmed_count = sum(
        str(row.get("review_status") or "").strip() == "confirmed" for row in rows
    )
    summary_confirmed = summary.get("confirmed_count")
    metrics_confirmed = metrics.get("confirmed")
    if (
        type(summary_confirmed) is not int
        or type(metrics_confirmed) is not int
        or summary_confirmed != confirmed_count
        or metrics_confirmed != confirmed_count
    ):
        raise OperatorHandoffError(
            f"Acceptance snapshot confirmed_count does not match manifest: {summary_path}"
        )
    actual_false_positives = sum(
        str(row.get("review_status") or "").strip() == "confirmed"
        and str(row.get("expected_verdict") or "").strip() != "NG"
        and str(row.get("machine_status") or "").strip() == "NG"
        for row in rows
    )
    actual_false_negatives = sum(
        str(row.get("review_status") or "").strip() == "confirmed"
        and str(row.get("expected_verdict") or "").strip() == "NG"
        and str(row.get("machine_status") or "").strip() == "OK"
        for row in rows
    )
    for field_name, actual_value in (
        ("fp", actual_false_positives),
        ("fn", actual_false_negatives),
    ):
        configured_value = metrics.get(field_name)
        if type(configured_value) is not int or configured_value != actual_value:
            raise OperatorHandoffError(
                "Acceptance snapshot metrics do not match manifest: "
                f"{summary_path}: {field_name}"
            )
    return actual_manifest_sha256


def find_deployed_training_weight(handoff: OperatorHandoff) -> Path | None:
    """Find the current PyTorch checkpoint used as the fine-tuning base.

    Args:
        handoff: Validated operator handoff identifying the product and area.

    Returns:
        ``best.pt`` or ``last.pt`` from the deployed station, when available.
    """
    target = handoff.selected_target
    station_dir = (
        handoff.inference_models_dir / target.product / target.area / "yolo"
    ).resolve()
    weights_dir = station_dir / "weights"
    runtime_weight = find_deployed_runtime_weight(handoff)
    manifest_path = station_dir / "deployment_manifest.yaml"
    if manifest_path.is_file():
        try:
            manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise OperatorHandoffError(
                f"Unable to read deployment artifact contract: {exc}"
            ) from exc
        if not isinstance(manifest, dict):
            raise OperatorHandoffError("Deployment artifact contract is invalid.")
        training_name = str(manifest.get("training_weight_file") or "").strip()
        training_sha256 = (
            str(manifest.get("training_weight_sha256") or "").strip().lower()
        )
        if training_name and training_sha256:
            candidate = (weights_dir / Path(training_name).name).resolve()
            if (
                candidate.parent != weights_dir.resolve()
                or candidate.suffix.lower() != ".pt"
            ):
                raise OperatorHandoffError(
                    "Deployment training-weight contract contains an unsafe path."
                )
            if not candidate.is_file():
                raise OperatorHandoffError(
                    f"Paired deployed training weight is missing: {candidate}"
                )
            if _sha256_file(candidate) != training_sha256:
                raise OperatorHandoffError(
                    "Paired deployed training weight checksum does not match."
                )
            deployed_file = str(manifest.get("deployed_file") or "").strip()
            runtime_sha256 = str(manifest.get("weight_sha256") or "").strip().lower()
            if runtime_weight is None or runtime_weight.name != deployed_file:
                raise OperatorHandoffError(
                    "Runtime model does not match the deployment artifact contract."
                )
            if runtime_sha256 and _sha256_file(runtime_weight) != runtime_sha256:
                raise OperatorHandoffError(
                    "Runtime model checksum does not match the deployment contract."
                )
            return candidate

    if runtime_weight is not None and runtime_weight.suffix.lower() == ".pt":
        return runtime_weight
    if runtime_weight is not None:
        raise OperatorHandoffError(
            "deployed_training_pair_missing: the current runtime model is "
            f"{runtime_weight.name}, but no exact paired .pt training weight was "
            "recorded. Re-deploy the current model with an artifact contract before "
            "retraining."
        )
    for filename in ("best.pt", "last.pt"):
        candidate = weights_dir / filename
        if candidate.is_file():
            return candidate.resolve()
    versioned = sorted(
        weights_dir.glob("*.pt"),
        key=lambda candidate: candidate.stat().st_mtime_ns,
        reverse=True,
    )
    return versioned[0].resolve() if versioned else None


def _summarize_operator_feedback(
    target: OperatorTarget, corrected_ids: frozenset[str]
) -> dict[str, int]:
    """Count the submitted feedback types used to decide training eligibility.

    ``corrected_ids`` are the samples whose boxes a person changed. A confirmed
    NG among them teaches the model something, unlike one it already had right.
    """
    submitted_ids = set(target.sample_ids)
    summary = {
        "submitted_count": len(submitted_ids),
        "corrected_count": 0,
        "verified_empty_count": 0,
        "confirmed_count": 0,
        "position_false_reject_count": 0,
        "unknown_count": 0,
        "actionable_count": 0,
    }
    if not submitted_ids:
        return summary
    manifest_path = target.dataset_root / "metadata" / "review_dataset_manifest.csv"
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = [
                row
                for row in csv.DictReader(handle)
                if str(row.get("sample_id") or "") in submitted_ids
            ]
    except (OSError, UnicodeDecodeError, csv.Error):
        summary["unknown_count"] = len(submitted_ids)
        return summary

    seen_ids: set[str] = set()
    correction_labels = {"false_positive", "false_negative", "wrong_box", "wrong_class"}
    for row in rows:
        sample_id = str(row.get("sample_id") or "")
        if not sample_id or sample_id in seen_ids:
            continue
        seen_ids.add(sample_id)
        review_label = str(row.get("review_label") or "").strip().lower()
        annotation_status = str(row.get("annotation_status") or "").strip().lower()
        if review_label in correction_labels:
            summary["corrected_count"] += 1
        elif review_label == "verified_empty" or annotation_status == "verified_empty":
            summary["verified_empty_count"] += 1
        elif review_label == "position_false_reject":
            summary["position_false_reject_count"] += 1
        elif review_label == "confirmed_ng" and sample_id in corrected_ids:
            summary["corrected_count"] += 1
        elif review_label == "confirmed_ng":
            summary["confirmed_count"] += 1
        else:
            summary["unknown_count"] += 1
    summary["unknown_count"] += len(submitted_ids - seen_ids)
    summary["actionable_count"] = (
        summary["corrected_count"]
        + summary["verified_empty_count"]
        + summary["position_false_reject_count"]
    )
    return summary


def _summarize_position_golden_samples(
    target: OperatorTarget,
) -> PositionGoldenSummary:
    """Resolve disjoint OK/NG position cohorts from the review manifest."""
    manifest_path = target.dataset_root / "metadata" / "review_dataset_manifest.csv"
    try:
        with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, UnicodeDecodeError, csv.Error):
        return PositionGoldenSummary()

    ok_sample_ids: set[str] = set()
    ng_sample_ids: set[str] = set()
    for row in rows:
        explicit_status = str(
            row.get("position_golden_status") or ""
        ).strip().upper()
        review_label = str(row.get("review_label") or "").strip().lower()
        reasons = {
            reason.strip().upper()
            for reason in str(row.get("decision_reasons") or "").split("|")
            if reason.strip()
        }
        sample_id = str(
            row.get("sample_id") or row.get("output_image") or ""
        ).strip()
        if not sample_id:
            continue
        if explicit_status == "PASS":
            ok_sample_ids.add(sample_id)
            ng_sample_ids.discard(sample_id)
        elif explicit_status == "FAIL":
            ng_sample_ids.add(sample_id)
            ok_sample_ids.discard(sample_id)
        elif review_label == "position_false_reject":
            ok_sample_ids.add(sample_id)
            ng_sample_ids.discard(sample_id)
        elif (
            review_label == "confirmed_ng" and reasons == {"POSITION_SHIFT"}
        ):
            if sample_id not in ok_sample_ids:
                ng_sample_ids.add(sample_id)
    return PositionGoldenSummary(
        ok_sample_ids=tuple(sorted(ok_sample_ids)),
        ng_sample_ids=tuple(sorted(ng_sample_ids)),
    )


def _resolve_position_validation_requirement(
    handoff: OperatorHandoff,
    *,
    station_position_enabled: bool | None,
    goldens: PositionGoldenSummary,
) -> bool:
    """Resolve the selected mode and fail before training on unsafe requests."""
    mode = handoff.training_options.position_training_mode
    activation = handoff.training_options.position_activation
    if handoff.schema_version < 5 and mode == POSITION_MODE_AUTO:
        # Legacy handoffs did not carry an explicit position intent. Preserve a
        # known-disabled station, but never let an active station discover
        # missing golden evidence only after expensive YOLO training.
        if station_position_enabled is None and not goldens.all_sample_ids:
            raise OperatorHandoffError(
                "position_training_preflight_failed: legacy handoff cannot "
                "determine whether station position detection is enabled. "
                "Open the job from the current inference GUI and submit it again."
            )
        required = station_position_enabled is True or bool(goldens.all_sample_ids)
    elif mode == POSITION_MODE_YOLO_ONLY:
        if station_position_enabled is None:
            # A product made by 新模型 whose "position off" was never written
            # (GAP-20): collecting data cannot fix this, an engineer can.
            raise OperatorHandoffError(
                "position_setting_missing: the station has no position setting "
                "for this product/area; YOLO-only retraining needs it explicitly "
                "disabled on the engineering page."
            )
        if station_position_enabled is not False:
            raise OperatorHandoffError(
                "position_training_preflight_failed: YOLO-only mode requires a "
                "station whose position detection is explicitly disabled."
            )
        required = False
    elif mode == POSITION_MODE_CALIBRATE_VALIDATE:
        required = True
    else:
        required = (
            station_position_enabled is not False
            or bool(goldens.all_sample_ids)
        )

    if activation == POSITION_ACTIVATION_ENABLE_AFTER_GATE and not required:
        raise OperatorHandoffError(
            "position_training_preflight_failed: position detection cannot be "
            "enabled because this job will not run position validation."
        )

    minimum_ok_samples = OPERATOR_MIN_IMAGES_PER_SPLIT[2][1]
    if (
        required
        and len(goldens.ok_sample_ids) < minimum_ok_samples
    ):
        raise OperatorHandoffError(
            "position_training_preflight_failed: position calibration/validation "
            f"requires at least {minimum_ok_samples} eligible OK golden samples; "
            f"found {len(goldens.ok_sample_ids)} OK and "
            f"{len(goldens.ng_sample_ids)} NG."
        )
    return required


def _station_position_enabled(handoff: OperatorHandoff) -> bool | None:
    """Read current runtime activation; unknown values retain the strict gate."""
    target = handoff.selected_target
    config_path = (
        handoff.inference_models_dir
        / target.product
        / target.area
        / "yolo"
        / "config.yaml"
    )
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(config, dict):
        return None
    position_config = config.get("position_config")
    if not isinstance(position_config, dict):
        return None
    product_config = position_config.get(target.product)
    if not isinstance(product_config, dict):
        return None
    area_config = product_config.get(target.area)
    if not isinstance(area_config, dict):
        return None
    return bool(area_config.get("enabled", False))


def _sha256_file(path: Path) -> str:
    """Return a stable artifact identity for deployment-contract validation."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_deployed_runtime_weight(handoff: OperatorHandoff) -> Path | None:
    """Resolve the exact runtime artifact referenced by deployed config.yaml."""
    target = handoff.selected_target
    station_dir = (
        handoff.inference_models_dir / target.product / target.area / "yolo"
    ).resolve()
    config_path = station_dir / "config.yaml"
    if not config_path.is_file():
        return None
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    if not isinstance(payload, dict):
        return None
    raw_weights = str(payload.get("weights") or "").strip()
    if not raw_weights:
        return None
    path = Path(raw_weights)
    inference_project_root = (
        handoff.inference_project_root
        if handoff.inference_project_root is not None
        else handoff.inference_models_dir.parent
    ).resolve()
    models_prefixed_candidate = (
        handoff.inference_models_dir.joinpath(*path.parts[1:])
        if (
            not path.is_absolute()
            and path.parts
            and path.parts[0].casefold() == "models"
            and all(part not in {".", ".."} for part in path.parts[1:])
        )
        else None
    )
    candidates = (
        [path]
        if path.is_absolute()
        else [
            *(
                [models_prefixed_candidate]
                if models_prefixed_candidate is not None
                else []
            ),
            inference_project_root / path,
            station_dir / path,
        ]
    )
    allowed_roots = (inference_project_root, handoff.inference_models_dir.resolve())
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if any(resolved.is_relative_to(root) for root in allowed_roots) and resolved.is_file():
            return resolved
    return None


def _handoff_with_snapshot(
    handoff: OperatorHandoff, source_target: OperatorTarget, snapshot_root: Path
) -> OperatorHandoff:
    snapshot_target = replace(
        source_target,
        dataset_root=snapshot_root.resolve(),
        ready_count=_csv_row_count(
            snapshot_root / "metadata" / "review_dataset_manifest.csv"
        ),
        total_ready_count=_csv_row_count(
            snapshot_root / "metadata" / "review_dataset_manifest.csv"
        ),
        pending_count=0,
    )
    targets = tuple(
        snapshot_target if target is source_target else target
        for target in handoff.targets
    )
    return replace(
        handoff,
        ready_count=snapshot_target.ready_count,
        pending_count=0,
        targets=targets,
    )


def _snapshot_is_complete(snapshot_root: Path, manifest_path: Path) -> bool:
    if not manifest_path.is_file():
        return False
    return all(
        path.exists()
        for path in (
            snapshot_root / "raw" / "images",
            snapshot_root / "raw" / "labels",
            snapshot_root / "metadata" / "review_dataset_manifest.csv",
        )
    )


def _copy_directory_files(source: Path, destination: Path) -> int:
    destination.mkdir(parents=True, exist_ok=True)
    count = 0
    for source_path in sorted(source.iterdir()):
        if not source_path.is_file() or source_path.name.startswith("."):
            continue
        shutil.copy2(source_path, destination / source_path.name)
        count += 1
    return count


def _directory_file_count(path: Path) -> int:
    """Count non-temporary files in one job-snapshot directory."""
    return sum(
        candidate.is_file() and not candidate.name.startswith(".")
        for candidate in path.iterdir()
    )


def _copy_legacy_raw_pairs(
    handoff: OperatorHandoff,
    target: OperatorTarget,
    destination_images: Path,
    destination_labels: Path,
) -> int:
    """Overlay validated product/area legacy raw pairs into a job snapshot."""
    legacy_root = handoff.data_root / target.product / "raw"
    legacy_images = legacy_root / "images"
    legacy_labels = legacy_root / "labels"
    if not legacy_images.is_dir() or not legacy_labels.is_dir():
        return 0

    target_token = f"_{target.product}_{target.area}_".casefold()
    copied_count = 0
    for source_image in sorted(legacy_images.iterdir()):
        if (
            not source_image.is_file()
            or source_image.suffix.casefold() not in YOLO_IMAGE_SUFFIXES
            or target_token not in source_image.stem.casefold()
        ):
            continue
        source_label = legacy_labels / f"{source_image.stem}.txt"
        if not source_label.is_file():
            raise OperatorHandoffError(
                f"Legacy training image has no matching label: {source_image.name}"
            )
        try:
            label_text = source_label.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            raise OperatorHandoffError(
                f"Unable to read legacy label {source_label.name}: {exc}"
            ) from exc
        errors = validate_yolo_label_text(label_text, len(target.class_names))
        if errors:
            raise OperatorHandoffError(
                f"Invalid legacy label {source_label.name}: " + "; ".join(errors[:5])
            )

        image_copied = _copy_snapshot_file(
            source_image, destination_images / source_image.name
        )
        _copy_snapshot_file(source_label, destination_labels / source_label.name)
        copied_count += int(image_copied)
    return copied_count


def _copy_snapshot_file(source: Path, destination: Path) -> bool:
    """Copy without overwriting different job-snapshot content."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not filecmp.cmp(source, destination, shallow=False):
            raise OperatorHandoffError(
                f"Conflicting snapshot file name: {destination.name}"
            )
        return False
    shutil.copy2(source, destination)
    return True


def _string_tuple(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in value if str(item).strip())


def _class_schema_hash(class_names: tuple[str, ...]) -> str:
    """Return the checksum used by the inference-to-training class contract."""
    serialized = json.dumps(
        [str(name) for name in class_names],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def _manifest_sample_ids(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return {
                str(row.get("sample_id") or row.get("image_sha256") or "")
                for row in csv.DictReader(handle)
                if str(row.get("sample_id") or row.get("image_sha256") or "")
            }
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise OperatorHandoffError(
            f"Unable to read annotation manifest: {exc}"
        ) from exc


def _csv_row_count(path: Path) -> int:
    if not path.is_file():
        return 0
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            return sum(1 for _row in csv.DictReader(handle))
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise OperatorHandoffError(f"Unable to read dataset manifest: {exc}") from exc


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _validate_segment(value: str, field_name: str) -> None:
    """Reject path separators and unsafe product/area values."""
    if value in {".", ".."} or any(
        not (character.isalnum() or character in "._-") for character in value
    ):
        raise OperatorHandoffError(f"Invalid {field_name}: {value!r}")
