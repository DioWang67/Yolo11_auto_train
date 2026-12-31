from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import zipfile
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator

import yaml  # type: ignore[import]

from picture_tool.train import anomalib_compat, anomalib_station_input, pretrained_weights
from picture_tool.train.anomalib_station_input import STATION_INPUT_TRANSFORM

IMAGE_EXTENSIONS = (".bmp", ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp")


@dataclass(frozen=True)
class AnomalibModelOption:
    """Human-facing summary for a supported Anomalib model option."""

    name: str
    class_path: str
    summary: str
    best_for: str
    trade_off: str
    default_backbone: str
    default_layers: tuple[str, ...]
    default_n_features: int | None = None


MODEL_OPTIONS: dict[str, AnomalibModelOption] = {
    "padim": AnomalibModelOption(
        name="padim",
        class_path="anomalib.models.Padim",
        summary="Fast feature-statistics baseline with predictable CPU runtime.",
        best_for="Quick PCBA baselines, small datasets, and integration checks.",
        trade_off="Usually less flexible than PatchCore on subtle or varied defects.",
        default_backbone="resnet18",
        default_layers=("layer1",),
        default_n_features=16,
    ),
    "patchcore": AnomalibModelOption(
        name="patchcore",
        class_path="anomalib.models.Patchcore",
        summary="Memory-bank nearest-neighbor anomaly detector.",
        best_for="Higher-quality anomaly localization when you can spend more memory/time.",
        trade_off="Heavier than PaDiM and more sensitive to feature/memory settings.",
        default_backbone="resnet18",
        # Anomalib's own default. The 2026-12-02 sandbox AUROC of 0.984 on
        # Cable1/A was split by image, with the same boards in training and
        # test; against good boards it had not seen the mean is 0.75.
        default_layers=("layer2", "layer3"),
        default_n_features=None,
    ),
    "efficientad": AnomalibModelOption(
        name="efficientad",
        class_path="anomalib.models.EfficientAd",
        summary="Student-teacher anomaly detector with real optimization steps.",
        best_for="Validated anomaly training when you can spend more time than PaDiM.",
        trade_off=(
            "Slower, downloads EfficientAD support weights/data on first run, "
            "and thresholds still need abnormal validation."
        ),
        default_backbone="efficientad-small",
        default_layers=(),
        default_n_features=None,
    ),
}


@dataclass(frozen=True)
class AnomalibTrainingConfig:
    """Validated configuration for a local Anomalib training run.

    Args:
        name: Dataset/run name passed to Anomalib.
        root: Dataset root directory.
        normal_dir: Directory containing normal training images. Relative paths
            are resolved from ``root``.
        project: Output root directory for Anomalib artifacts.
        model: Supported Anomalib model name.
        task: Accepted for older configs and ignored: Anomalib 2.x infers the
            task from whether masks are present.
        image_size: Square resize size applied by the model's pre-processor.
        train_batch_size: Training dataloader batch size.
        eval_batch_size: Validation/test dataloader batch size.
        num_workers: Dataloader worker count.
        accelerator: Lightning accelerator.
        devices: Lightning devices argument.
        max_epochs: Maximum training epochs.
        seed: Seed for the data split and for every random draw in training
            (PatchCore's coreset start and random projection, an untrained
            backbone's initialisation). ``None`` leaves training unseeded, so
            the same images train a different model each run.
        normal_split_ratio: Ratio used when Anomalib needs to split normal data.
        val_split_mode: Validation split mode.
        val_split_ratio: Validation split ratio when splitting from train.
        test_split_mode: Test split mode.
        test_split_ratio: Test split ratio for synthetic/from-train modes.
        abnormal_dir: Optional abnormal test image directory.
        normal_test_dir: Optional normal test image directory.
        mask_dir: Optional ground-truth mask directory.
        pre_trained: Whether to use pretrained backbone weights.
        backbone: Backbone name for supported models.
        layers: Backbone layers for supported models.
        n_features: Optional PaDiM embedding feature count.
        coreset_sampling_ratio: Patchcore coreset ratio.
        num_neighbors: Patchcore nearest neighbor count.
        patch_anomalib_symlink: Avoid Anomalib's versioned ``latest`` symlink on
            Windows workstations that do not have symlink privileges.
        require_anomalous_validation: Fail fast if no abnormal validation/test
            data is configured.
        limit_train_batches: Optional Lightning smoke-test limit.
        limit_val_batches: Optional Lightning smoke-test limit.
    """

    name: str
    root: Path
    normal_dir: Path
    project: Path
    model: str = "padim"
    task: str = "segmentation"
    image_size: int = 256
    train_batch_size: int = 8
    eval_batch_size: int = 8
    num_workers: int = 0
    accelerator: str = "auto"
    devices: str | int = "auto"
    max_epochs: int = 1
    seed: int | None = 42
    normal_split_ratio: float = 0.2
    val_split_mode: str = "from_train"
    val_split_ratio: float = 0.2
    test_split_mode: str = "none"
    test_split_ratio: float = 0.2
    abnormal_dir: Path | None = None
    normal_test_dir: Path | None = None
    mask_dir: Path | None = None
    pre_trained: bool = False
    backbone: str = "resnet18"
    layers: tuple[str, ...] = ("layer1",)
    n_features: int | None = 16
    coreset_sampling_ratio: float = 0.1
    num_neighbors: int = 9
    patch_anomalib_symlink: bool = True
    require_anomalous_validation: bool = False
    limit_train_batches: int | float | None = None
    limit_val_batches: int | float | None = None


@dataclass(frozen=True)
class AnomalibFolderTrainingResult:
    """Result summary for the folder-first Anomalib training entrypoint.

    Args:
        run_dir: Anomalib output directory.
        checkpoint_path: Lightning checkpoint path if one was produced.
        report_path: JSON report path.
        baseline_only: Whether the run lacks abnormal validation/test images.
        normal_image_count: Number of normal training images.
        abnormal_image_count: Number of abnormal images configured.
    """

    run_dir: Path
    checkpoint_path: Path | None
    report_path: Path
    baseline_only: bool
    normal_image_count: int
    abnormal_image_count: int


@dataclass(frozen=True)
class AnomalibDeploymentResult:
    """Result summary for deploying an Anomalib run into yolo11_inference."""

    deploy_dir: Path
    config_path: Path
    checkpoint_path: Path
    report_path: Path | None
    baseline_only: bool
    usable_for_deployment: bool
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnomalibPackageResult:
    """Result summary for an inference-ready Anomalib zip package."""

    package_dir: Path
    zip_path: Path
    config_path: Path
    checkpoint_path: Path
    report_path: Path | None
    manifest_path: Path
    baseline_only: bool
    usable_for_deployment: bool
    warnings: list[str] = field(default_factory=list)


def parse_anomalib_training_config(config: dict[str, Any]) -> AnomalibTrainingConfig:
    """Parse and validate the ``anomalib_training`` config block.

    Args:
        config: Full pipeline configuration.

    Returns:
        Validated Anomalib training config.

    Raises:
        ValueError: If required fields are missing or invalid.
    """
    raw = config.get("anomalib_training")
    if not isinstance(raw, dict):
        raise ValueError("Missing required config section: anomalib_training")

    root = Path(str(raw.get("root", "./data/anomaly"))).expanduser()
    normal_dir = _resolve_folder_path(root, raw.get("normal_dir", "train/good"))
    cfg = AnomalibTrainingConfig(
        name=str(raw.get("name", "anomaly")),
        root=root,
        normal_dir=normal_dir,
        project=Path(str(raw.get("project", "./runs/anomalib"))).expanduser(),
        model=_normalize_model_name(str(raw.get("model", "padim"))),
        task=str(raw.get("task", "segmentation")),
        image_size=int(raw.get("image_size", 256)),
        train_batch_size=int(raw.get("train_batch_size", 8)),
        eval_batch_size=int(raw.get("eval_batch_size", 8)),
        num_workers=int(raw.get("num_workers", 0)),
        accelerator=str(raw.get("accelerator", "auto")),
        devices=raw.get("devices", "auto"),
        max_epochs=int(raw.get("max_epochs", 1)),
        seed=_optional_int(raw.get("seed", 42)),
        normal_split_ratio=float(raw.get("normal_split_ratio", 0.2)),
        val_split_mode=str(raw.get("val_split_mode", "from_train")),
        val_split_ratio=float(raw.get("val_split_ratio", 0.2)),
        test_split_mode=str(raw.get("test_split_mode", "none")),
        test_split_ratio=float(raw.get("test_split_ratio", 0.2)),
        abnormal_dir=_optional_folder_path(root, raw.get("abnormal_dir")),
        normal_test_dir=_optional_folder_path(root, raw.get("normal_test_dir")),
        mask_dir=_optional_folder_path(root, raw.get("mask_dir")),
        pre_trained=bool(raw.get("pre_trained", False)),
        backbone=str(raw.get("backbone", "resnet18")),
        layers=tuple(str(layer) for layer in raw.get("layers", ["layer1"])),
        n_features=_optional_int(raw.get("n_features", 16)),
        coreset_sampling_ratio=float(raw.get("coreset_sampling_ratio", 0.1)),
        num_neighbors=int(raw.get("num_neighbors", 9)),
        patch_anomalib_symlink=bool(
            raw.get("patch_anomalib_symlink", platform.system() == "Windows")
        ),
        require_anomalous_validation=bool(
            raw.get("require_anomalous_validation", False)
        ),
        limit_train_batches=raw.get("limit_train_batches"),
        limit_val_batches=raw.get("limit_val_batches"),
    )

    _validate_training_config(cfg)
    _validate_folder_dataset(cfg)
    return cfg


def train_anomalib(
    config: dict[str, Any],
    *,
    logger: logging.Logger | None = None,
) -> Path:
    """Train an Anomalib model from the pipeline configuration.

    Args:
        config: Full pipeline configuration containing ``anomalib_training``.
        logger: Optional logger.

    Returns:
        The expected Anomalib run directory.

    Raises:
        ImportError: If Anomalib is not installed.
        RuntimeError: If Anomalib training fails.
        ValueError: If configuration or dataset layout is invalid.
    """
    log = logger or logging.getLogger(__name__)
    source_cfg = parse_anomalib_training_config(config)

    try:
        from anomalib.engine import Engine  # type: ignore
    except (ImportError, AttributeError) as exc:
        # AttributeError: anomalib 1.x imports imgaug, which dies on numpy 2.
        raise ImportError(
            "anomalib 2.x is required for anomalib_train. Install "
            "requirements/requirements.txt into the training environment."
        ) from exc

    cfg = _with_station_input(source_cfg, log)
    _seed_training_randomness(cfg.seed, log)
    datamodule = _build_datamodule(cfg)
    model = _build_model(cfg)
    trainer_kwargs = _trainer_kwargs(cfg)
    expected_run_dir = _expected_workspace_dir(cfg, model_name=getattr(model, "name", cfg.model))

    log.info(
        "Starting Anomalib training | model=%s seed=%s dataset=%s root=%s normal=%s output=%s",
        cfg.model,
        cfg.seed,
        cfg.name,
        cfg.root,
        cfg.normal_dir,
        expected_run_dir,
    )

    try:
        with _anomalib_symlink_patch(cfg.patch_anomalib_symlink):
            engine = Engine(default_root_dir=cfg.project, **trainer_kwargs)
            engine.fit(model=model, datamodule=datamodule)
    except Exception as exc:
        raise RuntimeError(f"Anomalib training failed: {exc}") from exc

    _write_training_metadata(
        expected_run_dir, cfg, station_input=STATION_INPUT_TRANSFORM, source_root=source_cfg.root
    )
    log.info("Anomalib training complete: %s", expected_run_dir)
    return expected_run_dir


def _seed_training_randomness(seed: int | None, log: logging.Logger) -> None:
    """Make the same images train the same model.

    PatchCore's coreset starts from a ``torch.randint`` pick and reduces
    features with a projection drawn from torch's and numpy's global
    generators; an untrained backbone is initialised from torch's. Unseeded,
    two trainings of Cable1/A on identical images (2026-12-07) shifted every
    score by about 0.14 and moved 13 of 149 verdicts across the 0.5 threshold,
    so a retrain changed which boards fail. The datamodule's split seed does
    not reach any of these draws.
    """
    if seed is None:
        log.warning(
            "Anomalib training seed is None: the same images will train a different model each run"
        )
        return

    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)  # sklearn's sample_without_replacement reads the legacy global state
    torch.manual_seed(seed)


def _with_station_input(cfg: AnomalibTrainingConfig, log: logging.Logger) -> AnomalibTrainingConfig:
    """Train on the picture the station feeds anomalib, not on the folder's raw files.

    See :mod:`picture_tool.train.anomalib_station_input`. The converted copy
    lives next to the run output, so the source folders are never modified.
    """
    station_root = cfg.project / "station_input" / cfg.name
    if station_root.exists():
        shutil.rmtree(station_root)

    def convert(folder: Path | None, *, masks: bool = False) -> Path | None:
        if folder is None:
            return None
        try:
            relative = folder.relative_to(cfg.root)
        except ValueError:
            relative = Path(folder.name)
        target = station_root / relative
        written = anomalib_station_input.convert_tree(folder, target, masks=masks)
        log.info("Station-format training input: %d files %s -> %s", written, folder, target)
        return target

    normal_dir = convert(cfg.normal_dir)
    assert normal_dir is not None  # normal_dir is required by the config
    return replace(
        cfg,
        root=station_root,
        normal_dir=normal_dir,
        abnormal_dir=convert(cfg.abnormal_dir),
        normal_test_dir=convert(cfg.normal_test_dir),
        mask_dir=convert(cfg.mask_dir, masks=True),
    )


def train_anomalib_folder(
    input_dir: Path,
    *,
    product: str,
    area: str,
    project: Path | None = None,
    model: str = "padim",
    image_size: int = 256,
    batch_size: int = 8,
    max_epochs: int = 1,
    accelerator: str = "cpu",
    devices: str | int = 1,
    pre_trained: bool = False,
    require_anomalous_validation: bool = False,
    force: bool = False,
    tmp_dir: Path | None = None,
    logger: logging.Logger | None = None,
    backbone: str | None = None,
    layers: Sequence[str] | None = None,
) -> AnomalibFolderTrainingResult:
    """Train Anomalib directly from a product/area folder.

    The function recognizes the common project layouts used by this repository:
    ``split/train/images``, Anomalib-style ``train/good`` plus optional
    ``test/good`` and ``test/bad``, or a plain image folder.

    Args:
        input_dir: Product/area folder or direct normal image folder.
        product: Product name used in output metadata.
        area: Area name used in output metadata.
        project: Optional output root. Defaults to ``runs/anomalib/<product>/<area>``.
        model: Supported Anomalib model name.
        image_size: Square resize size.
        batch_size: Train and eval batch size.
        max_epochs: Maximum training epochs.
        accelerator: Lightning accelerator.
        devices: Lightning devices argument.
        pre_trained: Whether to use pretrained backbone weights. The
            repository carries resnet18's, so this works offline.
        require_anomalous_validation: Fail when no abnormal folder is found.
        force: Retrain even if a checkpoint already exists.
        tmp_dir: Optional temp directory used to avoid full system temp drives.
        logger: Optional logger.
        backbone: Backbone name; defaults to the model's (``MODEL_OPTIONS``).
        layers: Backbone layers; defaults to the model's.

    Returns:
        Folder training result summary.

    Raises:
        ValueError: If no usable normal image folder is found.
        RuntimeError: If training fails.
    """
    log = logger or logging.getLogger(__name__)
    layout = infer_anomalib_folder_layout(input_dir)
    output_project = project or Path("runs") / "anomalib" / product / area
    run_name = f"{product}_{area}"
    normalized_model = _normalize_model_name(model)
    model_option = MODEL_OPTIONS[normalized_model]
    train_batch_size = batch_size
    eval_batch_size = batch_size
    if normalized_model == "efficientad" and batch_size != 1:
        log.warning(
            "EfficientAD requires train_batch_size=1; "
            "overriding requested batch_size=%s.",
            batch_size,
        )
        train_batch_size = 1
        eval_batch_size = 1

    cfg = {
        "anomalib_training": {
            "root": str(layout["root"]),
            "normal_dir": str(layout["normal_dir"]),
            "abnormal_dir": _string_or_none(layout.get("abnormal_dir")),
            "normal_test_dir": _string_or_none(layout.get("normal_test_dir")),
            "mask_dir": _string_or_none(layout.get("mask_dir")),
            "project": str(output_project),
            "name": run_name,
            "model": normalized_model,
            "task": "segmentation",
            "image_size": image_size,
            "train_batch_size": train_batch_size,
            "eval_batch_size": eval_batch_size,
            "num_workers": 0,
            "accelerator": accelerator,
            "devices": devices,
            "max_epochs": max_epochs,
            "val_split_mode": "from_train"
            if layout.get("abnormal_dir") is None
            else "from_test",
            "val_split_ratio": 0.2,
            "test_split_mode": "none"
            if layout.get("abnormal_dir") is None
            else "from_dir",
            "pre_trained": pre_trained,
            "backbone": backbone or model_option.default_backbone,
            "layers": list(layers or model_option.default_layers),
            "n_features": model_option.default_n_features,
            "patch_anomalib_symlink": True,
            "require_anomalous_validation": require_anomalous_validation,
        }
    }

    parsed_cfg = parse_anomalib_training_config(cfg)
    existing_run_dir = find_existing_anomalib_run(cfg)
    if existing_run_dir is not None and not force:
        log.info("Using existing Anomalib checkpoint: %s", existing_run_dir)
        return _write_folder_training_report(
            input_dir=input_dir,
            product=product,
            area=area,
            run_dir=existing_run_dir,
            cfg=cfg,
            parsed_cfg=parsed_cfg,
        )

    tmp_root = tmp_dir or Path("runs") / "tmp"
    with _temporary_training_env(tmp_root):
        run_dir = train_anomalib(cfg, logger=log)

    return _write_folder_training_report(
        input_dir=input_dir,
        product=product,
        area=area,
        run_dir=run_dir,
        cfg=cfg,
        parsed_cfg=parsed_cfg,
    )


def _write_folder_training_report(
    *,
    input_dir: Path,
    product: str,
    area: str,
    run_dir: Path,
    cfg: dict[str, Any],
    parsed_cfg: AnomalibTrainingConfig,
) -> AnomalibFolderTrainingResult:
    checkpoint_path = _find_checkpoint(run_dir)
    normal_count = _count_images(parsed_cfg.normal_dir)
    abnormal_count = (
        _count_images(parsed_cfg.abnormal_dir)
        if parsed_cfg.abnormal_dir is not None
        else 0
    )
    baseline_only = abnormal_count == 0
    station_input = _read_station_input(run_dir)
    warnings = _folder_training_warnings(baseline_only)
    if station_input != STATION_INPUT_TRANSFORM:
        warnings.append(
            "This run was not trained on the station's input format "
            "(640x640 letterbox, JPEG); the station would see different pictures."
        )
    report_path = run_dir / "training_report.json"
    report = {
        "product": product,
        "area": area,
        "input_dir": str(input_dir),
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path) if checkpoint_path else None,
        "baseline_only": baseline_only,
        "usable_for_deployment": not baseline_only and station_input == STATION_INPUT_TRANSFORM,
        "station_input": station_input,
        "normal_image_count": normal_count,
        "abnormal_image_count": abnormal_count,
        "warnings": warnings,
        "model_option": asdict(MODEL_OPTIONS[parsed_cfg.model]),
        "config": cfg["anomalib_training"],
    }
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

    return AnomalibFolderTrainingResult(
        run_dir=run_dir,
        checkpoint_path=checkpoint_path,
        report_path=report_path,
        baseline_only=baseline_only,
        normal_image_count=normal_count,
        abnormal_image_count=abnormal_count,
    )


def infer_anomalib_folder_layout(input_dir: Path) -> dict[str, Path | None]:
    """Infer Anomalib folder settings from a user-provided directory.

    Args:
        input_dir: Product/area folder or image folder.

    Returns:
        Mapping containing ``root``, ``normal_dir`` and optional test folders.

    Raises:
        ValueError: If no normal images can be found.
    """
    base = input_dir.expanduser()
    if not base.exists():
        raise ValueError(f"Input folder does not exist: {base}")

    # The YOLO split (split/train/images) is never a candidate: those images were
    # letterboxed and augmented for YOLO. Falling back to it silently is how the
    # PCBA1/B model was trained on pictures the station never shows it.
    candidates = [
        (base / "anomalib", Path("train/good")),
        (base, Path("train/good")),
        (base, Path("good")),
    ]
    for root, normal_rel in candidates:
        normal_abs = root / normal_rel
        if normal_abs.exists() and _count_images(normal_abs) > 0:
            return _layout_with_optional_test_dirs(root, normal_rel)

    # A plain image folder, but only a flat one: a product folder would pull in
    # raw/, processed/ and the YOLO split alike, since the count is recursive.
    direct_images = sum(
        1 for path in base.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if direct_images > 0 and direct_images == _count_images(base):
        return {
            "root": base.parent,
            "normal_dir": Path(base.name),
            "abnormal_dir": None,
            "normal_test_dir": None,
            "mask_dir": None,
        }

    raise ValueError(
        "No anomalib training images found. Put camera frames of good parts in "
        "anomalib/train/good (abnormal ones in anomalib/test/bad), or point at a flat "
        "folder of good frames. The YOLO split is not used: its images were prepared "
        "for YOLO, not taken the way the station takes them."
    )


def _read_station_input(run_dir: Path) -> dict[str, Any] | None:
    metadata_path = run_dir / "training_metadata.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    value = metadata.get("station_input")
    return value if isinstance(value, dict) else None


def supported_anomalib_models() -> list[AnomalibModelOption]:
    """Return supported model options in display order."""
    return [
        MODEL_OPTIONS["padim"],
        MODEL_OPTIONS["patchcore"],
        MODEL_OPTIONS["efficientad"],
    ]


def deploy_anomalib_run(
    run_dir: Path,
    *,
    inference_root: Path,
    product: str,
    area: str,
    threshold: float = 0.5,
    force: bool = False,
    allow_unvalidated: bool = False,
) -> AnomalibDeploymentResult:
    """Deploy a trained Anomalib run into yolo11_inference model layout.

    Args:
        run_dir: Anomalib run directory containing ``weights/lightning/*.ckpt``.
        inference_root: Root of the yolo11_inference repository.
        product: Product name.
        area: Area name.
        threshold: Runtime anomaly score threshold.
        force: Overwrite existing deployed files.
        allow_unvalidated: Deploy a run its report marks unusable (no abnormal
            images, or not trained on the station's input format). For
            experiments in a sandbox only; the deployed config keeps the marks.

    Returns:
        Deployment result summary.

    Raises:
        FileNotFoundError: If required source files are missing.
        FileExistsError: If destination files exist and ``force`` is false.
        AnomalibDeploymentRefused: If the run is not usable for deployment and
            ``allow_unvalidated`` is false.
    """
    resolved_run = run_dir.expanduser()
    checkpoint = _find_checkpoint(resolved_run)
    if checkpoint is None:
        raise FileNotFoundError(f"No Anomalib checkpoint found under {resolved_run}")

    report = _read_training_report(resolved_run)
    model_name = str((report.get("config") or {}).get("model", "padim"))
    model_option = MODEL_OPTIONS.get(_normalize_model_name(model_name), MODEL_OPTIONS["padim"])
    baseline_only = bool(report.get("baseline_only", True))
    usable_for_deployment = bool(report.get("usable_for_deployment", False))
    warnings = list(report.get("warnings") or [])
    if baseline_only and not warnings:
        warnings = _folder_training_warnings(True)
    _refuse_unusable(resolved_run, usable_for_deployment, warnings, allow_unvalidated)

    deploy_dir = inference_root / "models" / product / area / "anomalib"
    deploy_dir.mkdir(parents=True, exist_ok=True)
    # Same lock as the YOLO deploy and the station's version switching.
    from picture_tool.deploy_lock import acquire_deploy_lock, release_deploy_lock

    deploy_lock = acquire_deploy_lock(deploy_dir, timeout_seconds=30.0)
    try:
        return _write_anomalib_deployment(
            deploy_dir,
            checkpoint=checkpoint,
            resolved_run=resolved_run,
            report=report,
            model_option=model_option,
            product=product,
            area=area,
            threshold=threshold,
            force=force,
            baseline_only=baseline_only,
            usable_for_deployment=usable_for_deployment,
            warnings=warnings,
        )
    finally:
        release_deploy_lock(deploy_lock)


class AnomalibDeploymentRefused(RuntimeError):
    """A run its own training report marks as not usable for deployment."""


def _refuse_unusable(
    run_dir: Path, usable_for_deployment: bool, warnings: list[str], allow_unvalidated: bool
) -> None:
    """Enforce the report's usable_for_deployment mark for deploys and packages.

    The mark used to be recorded and then ignored (spec LIF-09): the PCBA1/B
    baseline model reached the station regardless.
    """
    if usable_for_deployment or allow_unvalidated:
        return
    raise AnomalibDeploymentRefused(
        f"{run_dir} is not usable for deployment: "
        + ("; ".join(warnings) or "its training report does not say it is")
        + ". Train with abnormal test images on the station's input format, or pass "
        "--allow-unvalidated for a sandbox experiment."
    )


def _write_anomalib_deployment(
    deploy_dir: Path,
    *,
    checkpoint: Path,
    resolved_run: Path,
    report: dict[str, Any],
    model_option: AnomalibModelOption,
    product: str,
    area: str,
    threshold: float,
    force: bool,
    baseline_only: bool,
    usable_for_deployment: bool,
    warnings: list[str],
) -> AnomalibDeploymentResult:
    weights_dir = deploy_dir / "weights"
    dest_checkpoint = weights_dir / "model.ckpt"
    dest_report = deploy_dir / "training_report.json"
    config_path = deploy_dir / "config.yaml"

    for path in (dest_checkpoint, dest_report, config_path):
        if path.exists() and not force:
            raise FileExistsError(f"Destination already exists: {path}. Use --force to overwrite.")

    weights_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, dest_checkpoint)
    compatibility = _stamp_checkpoint(dest_checkpoint, model_option, report)

    source_report = resolved_run / "training_report.json"
    report_path: Path | None = None
    if source_report.exists():
        shutil.copy2(source_report, dest_report)
        report_path = dest_report

    config = _build_inference_anomalib_config(
        product=product,
        area=area,
        model_option=model_option,
        threshold=threshold,
        baseline_only=baseline_only,
        usable_for_deployment=usable_for_deployment,
        warnings=warnings,
        compatibility=compatibility,
    )
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )

    return AnomalibDeploymentResult(
        deploy_dir=deploy_dir,
        config_path=config_path,
        checkpoint_path=dest_checkpoint,
        report_path=report_path,
        baseline_only=baseline_only,
        usable_for_deployment=usable_for_deployment,
        warnings=warnings,
    )


def package_anomalib_run(
    run_dir: Path,
    *,
    output_dir: Path,
    product: str,
    area: str,
    threshold: float = 0.5,
    force: bool = False,
    allow_unvalidated: bool = False,
) -> AnomalibPackageResult:
    """Create a zip package that can be extracted under yolo11_inference/models.

    A package is a deployment by hand, so it is held to the same rule as
    :func:`deploy_anomalib_run`.

    Args:
        run_dir: Anomalib run directory containing ``weights/lightning/*.ckpt``.
        output_dir: Directory where the package folder and zip are written.
        product: Product name used in the inference models path.
        area: Area name used in the inference models path.
        threshold: Runtime anomaly score threshold.
        force: Overwrite an existing package zip/files.
        allow_unvalidated: Package a run its report marks unusable (sandbox only).

    Returns:
        Package result summary.

    Raises:
        FileNotFoundError: If required source files are missing.
        FileExistsError: If destination files exist and ``force`` is false.
        AnomalibDeploymentRefused: If the run is not usable for deployment and
            ``allow_unvalidated`` is false.
    """
    resolved_run = run_dir.expanduser()
    checkpoint = _find_checkpoint(resolved_run)
    if checkpoint is None:
        raise FileNotFoundError(f"No Anomalib checkpoint found under {resolved_run}")

    report = _read_training_report(resolved_run)
    model_name = str((report.get("config") or {}).get("model", "padim"))
    model_option = MODEL_OPTIONS.get(_normalize_model_name(model_name), MODEL_OPTIONS["padim"])
    baseline_only = bool(report.get("baseline_only", True))
    usable_for_deployment = bool(report.get("usable_for_deployment", False))
    warnings = list(report.get("warnings") or [])
    if baseline_only and not warnings:
        warnings = _folder_training_warnings(True)
    _refuse_unusable(resolved_run, usable_for_deployment, warnings, allow_unvalidated)

    safe_model = model_option.name.replace("/", "_")
    package_name = f"{product}_{area}_anomalib_{safe_model}_package"
    package_dir = output_dir.expanduser() / package_name
    deploy_dir = package_dir / product / area / "anomalib"
    weights_dir = deploy_dir / "weights"
    dest_checkpoint = weights_dir / "model.ckpt"
    dest_report = deploy_dir / "training_report.json"
    config_path = deploy_dir / "config.yaml"
    manifest_path = deploy_dir / "package_manifest.json"
    readme_path = deploy_dir / "README.txt"
    zip_path = output_dir.expanduser() / f"{package_name}.zip"

    if force:
        if package_dir.exists():
            shutil.rmtree(package_dir)
        if zip_path.exists():
            zip_path.unlink()
    else:
        for path in (package_dir, zip_path):
            if path.exists():
                raise FileExistsError(
                    f"Package output already exists: {path}. Use --force to overwrite."
                )

    weights_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(checkpoint, dest_checkpoint)
    compatibility = _stamp_checkpoint(dest_checkpoint, model_option, report)

    source_report = resolved_run / "training_report.json"
    report_path: Path | None = None
    if source_report.exists():
        shutil.copy2(source_report, dest_report)
        report_path = dest_report

    config = _build_inference_anomalib_config(
        product=product,
        area=area,
        model_option=model_option,
        threshold=threshold,
        baseline_only=baseline_only,
        usable_for_deployment=usable_for_deployment,
        warnings=warnings,
        compatibility=compatibility,
    )
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )

    manifest = {
        "package_type": "yolo11_inference_anomalib_model",
        "extract_under": "yolo11_inference/models",
        "product": product,
        "area": area,
        "model": model_option.name,
        "class_path": model_option.class_path,
        "threshold": threshold,
        "baseline_only": baseline_only,
        "usable_for_deployment": usable_for_deployment,
        "warnings": warnings,
        "artifact_schema": compatibility["artifact_schema"],
        "compatibility": compatibility,
        "files": [
            f"{product}/{area}/anomalib/config.yaml",
            f"{product}/{area}/anomalib/training_report.json",
            f"{product}/{area}/anomalib/weights/model.ckpt",
        ],
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    readme_path.write_text(
        (
            "Extract this zip under yolo11_inference/models.\n"
            f"Expected checkpoint path: models/{product}/{area}/anomalib/weights/model.ckpt\n"
            f"baseline_only={str(baseline_only).lower()}\n"
            f"usable_for_deployment={str(usable_for_deployment).lower()}\n"
        ),
        encoding="utf-8",
    )

    _write_zip_from_package_dir(package_dir, zip_path)

    return AnomalibPackageResult(
        package_dir=package_dir,
        zip_path=zip_path,
        config_path=config_path,
        checkpoint_path=dest_checkpoint,
        report_path=report_path,
        manifest_path=manifest_path,
        baseline_only=baseline_only,
        usable_for_deployment=usable_for_deployment,
        warnings=warnings,
    )


def find_existing_anomalib_run(config: dict[str, Any]) -> Path | None:
    """Return the expected run directory if it already contains a checkpoint."""
    cfg = parse_anomalib_training_config(config)
    model_name = {
        "patchcore": "Patchcore",
        "efficientad": "EfficientAd",
    }.get(cfg.model, "Padim")
    run_dir = _expected_workspace_dir(cfg, model_name=model_name)
    checkpoint_dir = run_dir / "weights" / "lightning"
    if any(checkpoint_dir.glob("*.ckpt")):
        return run_dir
    return None


def _layout_with_optional_test_dirs(root: Path, normal_rel: Path) -> dict[str, Path | None]:
    normal_test_rel = _first_existing_relative(
        root,
        [Path("test/good"), Path("test/normal")],
    )
    abnormal_rel = _first_existing_relative(
        root,
        [Path("test/bad"), Path("test/abnormal"), Path("test/defect")],
    )
    mask_rel = _first_existing_relative(
        root,
        [Path("ground_truth/bad"), Path("ground_truth/abnormal"), Path("ground_truth/defect")],
    )
    return {
        "root": root,
        "normal_dir": normal_rel,
        "abnormal_dir": abnormal_rel,
        "normal_test_dir": normal_test_rel,
        "mask_dir": mask_rel,
    }


def _first_existing_relative(root: Path, candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if (root / candidate).exists() and _count_images(root / candidate) > 0:
            return candidate
    return None


def _string_or_none(value: object) -> str | None:
    if value is None:
        return None
    return str(value)


@contextmanager
def _temporary_training_env(tmp_dir: Path) -> Iterator[None]:
    tmp_dir.mkdir(parents=True, exist_ok=True)
    previous = {key: os.environ.get(key) for key in ("TEMP", "TMP", "YOLO_CONFIG_DIR")}
    os.environ["TEMP"] = str(tmp_dir.resolve())
    os.environ["TMP"] = str(tmp_dir.resolve())
    os.environ.setdefault("YOLO_CONFIG_DIR", str((Path("runs") / "ultralytics_config").resolve()))
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _find_checkpoint(run_dir: Path) -> Path | None:
    checkpoint_dir = run_dir / "weights" / "lightning"
    checkpoints = sorted(checkpoint_dir.glob("*.ckpt"))
    return checkpoints[-1] if checkpoints else None


def _read_training_report(run_dir: Path) -> dict[str, Any]:
    report_path = run_dir / "training_report.json"
    if not report_path.exists():
        return {
            "baseline_only": True,
            "usable_for_deployment": False,
            "warnings": ["training_report.json not found; deployment marked as baseline-only."],
            "config": {"model": "padim"},
        }
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Training report must be a JSON object: {report_path}")
    return raw


def _build_inference_anomalib_config(
    *,
    product: str,
    area: str,
    model_option: AnomalibModelOption,
    threshold: float,
    baseline_only: bool,
    usable_for_deployment: bool,
    warnings: list[str],
    compatibility: dict[str, Any],
) -> dict[str, Any]:
    ckpt_path = f"models/{product}/{area}/anomalib/weights/model.ckpt"
    return {
        "enable_yolo": False,
        "enable_anomalib": True,
        "output_dir": "Result",
        "anomalib_config": {
            "threshold": threshold,
            "output": f"Result/anomalib/{product}/{area}/YYYYMMDD",
            "baseline_only": baseline_only,
            "usable_for_deployment": usable_for_deployment,
            "warnings": warnings,
            "model": {"class_path": model_option.class_path},
            # Checked by the station before loading; see anomalib_compat.
            "compatibility": compatibility,
            "data": {},
            "models": {
                product: {
                    area: {
                        "ckpt_path": ckpt_path,
                        "threshold": threshold,
                        "baseline_only": baseline_only,
                        "usable_for_deployment": usable_for_deployment,
                    }
                }
            },
        },
    }


def _stamp_checkpoint(
    checkpoint: Path,
    model_option: AnomalibModelOption,
    report: dict[str, Any],
) -> dict[str, Any]:
    """Stamp a copied checkpoint, refusing to package one that cannot be stamped.

    A checkpoint that will not load with ``weights_only=True`` (any Anomalib
    1.x checkpoint) or will not score would be refused by the station anyway;
    failing here keeps it from being shipped at all.
    """
    image_size = int((report.get("config") or {}).get("image_size", 256))
    try:
        stamp = anomalib_compat.compute_stamp(
            checkpoint,
            class_path=model_option.class_path,
            image_size=image_size,
        )
    except Exception as exc:  # translate to the CLI's domain error, keep the cause
        raise RuntimeError(
            f"Cannot stamp Anomalib checkpoint {checkpoint} for deployment: {exc}. "
            "Only checkpoints trained with Anomalib 2.x can be packaged."
        ) from exc
    # The pictures the model was trained on; the station can compare it with
    # what it feeds the model. None for runs trained before it was recorded.
    return {**stamp, "input_transform": report.get("station_input")}


def _folder_training_warnings(baseline_only: bool) -> list[str]:
    if not baseline_only:
        return []
    return [
        "No abnormal validation/test images were configured.",
        "This run is a baseline-only model; adaptive thresholds are not deployment-grade.",
    ]


def _write_zip_from_package_dir(package_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(package_dir).as_posix())


def _resolve_folder_path(root: Path, value: object) -> Path:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return root / path


def _optional_folder_path(root: Path, value: object) -> Path | None:
    if value in (None, ""):
        return None
    return _resolve_folder_path(root, value)


def _optional_int(value: object) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, (str, bytes, bytearray, int, float)):
        return int(value)
    raise ValueError(f"Expected an integer-compatible value, got {type(value).__name__}")


def _normalize_model_name(value: str) -> str:
    normalized = value.strip().lower().replace("_", "").replace("-", "")
    aliases = {
        "padim": "padim",
        "paDiM".lower(): "padim",
        "patchcore": "patchcore",
        "efficientad": "efficientad",
        "efficientads": "efficientad",
        "efficientadsmall": "efficientad",
    }
    if normalized not in aliases:
        raise ValueError(
            "Unsupported anomalib_training.model. Supported values: padim, patchcore, efficientad"
        )
    return aliases[normalized]


def _validate_training_config(cfg: AnomalibTrainingConfig) -> None:
    if cfg.image_size <= 0:
        raise ValueError("anomalib_training.image_size must be greater than 0")
    if cfg.train_batch_size <= 0 or cfg.eval_batch_size <= 0:
        raise ValueError("Anomalib batch sizes must be greater than 0")
    if cfg.num_workers < 0:
        raise ValueError("anomalib_training.num_workers must be >= 0")
    if cfg.max_epochs <= 0:
        raise ValueError("anomalib_training.max_epochs must be greater than 0")
    if not 0 <= cfg.normal_split_ratio <= 1:
        raise ValueError("anomalib_training.normal_split_ratio must be between 0 and 1")
    if not 0 <= cfg.val_split_ratio <= 1:
        raise ValueError("anomalib_training.val_split_ratio must be between 0 and 1")
    if not 0 <= cfg.test_split_ratio <= 1:
        raise ValueError("anomalib_training.test_split_ratio must be between 0 and 1")
    if cfg.model == "patchcore" and cfg.num_neighbors <= 0:
        raise ValueError("anomalib_training.num_neighbors must be greater than 0")
    if cfg.model == "efficientad" and cfg.train_batch_size != 1:
        raise ValueError("anomalib_training.train_batch_size must be 1 for EfficientAD")
    if cfg.n_features is not None and cfg.n_features <= 0:
        raise ValueError("anomalib_training.n_features must be greater than 0")


def _validate_folder_dataset(cfg: AnomalibTrainingConfig) -> None:
    if not cfg.root.exists():
        raise ValueError(f"anomalib_training.root does not exist: {cfg.root}")
    if not cfg.normal_dir.exists():
        raise ValueError(
            "anomalib_training.normal_dir does not exist: "
            f"{cfg.normal_dir}. Expected normal images for training."
        )
    normal_count = _count_images(cfg.normal_dir)
    if normal_count == 0:
        raise ValueError(f"No normal training images found in {cfg.normal_dir}")
    if cfg.require_anomalous_validation and cfg.abnormal_dir is None:
        raise ValueError(
            "require_anomalous_validation is true but abnormal_dir is not configured"
        )
    for label, folder in (
        ("abnormal_dir", cfg.abnormal_dir),
        ("normal_test_dir", cfg.normal_test_dir),
        ("mask_dir", cfg.mask_dir),
    ):
        if folder is not None and not folder.exists():
            raise ValueError(f"anomalib_training.{label} does not exist: {folder}")


def _count_images(folder: Path) -> int:
    return sum(
        1
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def _build_datamodule(cfg: AnomalibTrainingConfig) -> Any:
    from anomalib.data import Folder  # type: ignore

    return Folder(
        name=cfg.name,
        root=cfg.root,
        normal_dir=_path_for_anomalib(cfg.root, cfg.normal_dir),
        abnormal_dir=_optional_path_for_anomalib(cfg.root, cfg.abnormal_dir),
        normal_test_dir=_optional_path_for_anomalib(cfg.root, cfg.normal_test_dir),
        mask_dir=_optional_path_for_anomalib(cfg.root, cfg.mask_dir),
        normal_split_ratio=cfg.normal_split_ratio,
        train_batch_size=cfg.train_batch_size,
        eval_batch_size=cfg.eval_batch_size,
        num_workers=cfg.num_workers,
        test_split_mode=cfg.test_split_mode,
        test_split_ratio=cfg.test_split_ratio,
        val_split_mode=cfg.val_split_mode,
        val_split_ratio=cfg.val_split_ratio,
        seed=cfg.seed,
    )


def _path_for_anomalib(root: Path, path: Path) -> Path:
    try:
        return path.resolve().relative_to(root.resolve())
    except ValueError:
        return path


def _optional_path_for_anomalib(root: Path, path: Path | None) -> Path | None:
    if path is None:
        return None
    return _path_for_anomalib(root, path)


def _build_model(cfg: AnomalibTrainingConfig) -> Any:
    # Anomalib 2.x resizes inside the model's pre-processor, not the datamodule.
    image_size = (cfg.image_size, cfg.image_size)
    if cfg.pre_trained and cfg.model in ("padim", "patchcore"):
        # timm would fetch these from the network; stations are offline.
        pretrained_weights.seed_hub_cache(cfg.backbone)
    if cfg.model == "padim":
        from anomalib.models import Padim  # type: ignore

        return Padim(
            backbone=cfg.backbone,
            layers=list(cfg.layers),
            pre_trained=cfg.pre_trained,
            n_features=cfg.n_features,
            pre_processor=Padim.configure_pre_processor(image_size=image_size),
        )

    if cfg.model == "efficientad":
        from anomalib.models import EfficientAd  # type: ignore

        _seed_efficientad_weights()
        return EfficientAd(
            model_size="small",
            pre_processor=EfficientAd.configure_pre_processor(image_size=image_size),
        )

    from anomalib.models import Patchcore  # type: ignore

    return Patchcore(
        backbone=cfg.backbone,
        layers=cfg.layers,
        pre_trained=cfg.pre_trained,
        coreset_sampling_ratio=cfg.coreset_sampling_ratio,
        num_neighbors=cfg.num_neighbors,
        pre_processor=Patchcore.configure_pre_processor(image_size=image_size),
    )


EFFICIENTAD_WEIGHTS_DIRNAME = "efficientad_pretrained_weights"


def _seed_efficientad_weights(source_root: Path = Path("pre_trained")) -> None:
    """Copy the repository's offline EfficientAD teacher weights into Anomalib's cache.

    Anomalib 1.x read ``./pre_trained`` relative to the working directory, which
    is where this repository keeps the weights. Anomalib 2.x reads the per-user
    cache directory instead and downloads into it when the folder is missing,
    which fails on an offline station. Seeding the cache keeps training offline.
    """
    from anomalib.utils.path import get_pretrained_weights_dir  # type: ignore

    source = source_root / EFFICIENTAD_WEIGHTS_DIRNAME
    target = get_pretrained_weights_dir() / EFFICIENTAD_WEIGHTS_DIRNAME
    if target.is_dir() or not source.is_dir():
        return
    shutil.copytree(source, target)


def _trainer_kwargs(cfg: AnomalibTrainingConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "accelerator": cfg.accelerator,
        "devices": cfg.devices,
        "max_epochs": cfg.max_epochs,
    }
    if cfg.limit_train_batches is not None:
        kwargs["limit_train_batches"] = cfg.limit_train_batches
    if cfg.limit_val_batches is not None:
        kwargs["limit_val_batches"] = cfg.limit_val_batches
    return kwargs


def _expected_workspace_dir(cfg: AnomalibTrainingConfig, *, model_name: str) -> Path:
    return cfg.project / model_name / cfg.name / "latest"


@contextmanager
def _anomalib_symlink_patch(enabled: bool) -> Iterator[None]:
    if not enabled:
        yield
        return

    import anomalib.engine.engine as engine_module  # type: ignore

    original = engine_module.create_versioned_dir

    def _create_latest_dir(root_dir: str | Path) -> Path:
        latest_dir = Path(root_dir) / "latest"
        latest_dir.mkdir(parents=True, exist_ok=True)
        return latest_dir

    engine_module.create_versioned_dir = _create_latest_dir
    try:
        yield
    finally:
        engine_module.create_versioned_dir = original


def _write_training_metadata(
    run_dir: Path,
    cfg: AnomalibTrainingConfig,
    *,
    station_input: dict[str, Any] | None = None,
    source_root: Path | None = None,
) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "config": _json_safe_config(cfg),
        "normal_image_count": _count_images(cfg.normal_dir),
        "abnormal_image_count": _count_images(cfg.abnormal_dir)
        if cfg.abnormal_dir is not None
        else 0,
        # Absent on runs trained before 2026-12-02: those saw the folder's raw
        # files, not the station's picture, and cannot be deployed.
        "station_input": station_input,
        "source_root": str(source_root) if source_root is not None else None,
    }
    (run_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _json_safe_config(cfg: AnomalibTrainingConfig) -> dict[str, Any]:
    data = asdict(cfg)
    for key, value in list(data.items()):
        if isinstance(value, Path):
            data[key] = str(value)
        elif isinstance(value, tuple):
            data[key] = list(value)
    return data
