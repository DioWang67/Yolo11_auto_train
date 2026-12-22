"""Purpose-oriented GUI workflows for pipeline task selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class WorkflowPreset:
    """A user-facing workflow mapped to concrete pipeline task keys.

    Args:
        name: Display name shown in the GUI.
        tasks: Concrete task names passed to the pipeline.
        description: Short explanation of the expected output.
    """

    name: str
    tasks: tuple[str, ...]
    description: str


TASK_DISPLAY_ORDER: tuple[str, ...] = (
    "format_conversion",
    "dataset_lint",
    "yolo_augmentation",
    "image_augmentation",
    "aug_preview",
    "dataset_splitter",
    "yolo_train",
    "yolo_evaluation",
    "position_validation",
    "artifact_bundle",
    "anomalib_train",
    "anomalib_package",
    "batch_inference",
    "anomaly_detection",
    "color_inspection",
    "color_verification",
    "qc_summary",
    "generate_report",
    # Last: tasks with no dependency between them run in this order, and the
    # smoke inference, QC and report must be able to stop a deploy. Before
    # 0.7.1 a retrain deployed first, so a failure after it left the station
    # changed and the job marked failed.
    "deploy",
)

#: What an operator job reports to the inference station when a task starts:
#: ``task -> (state, message, progress %)``. The percentages follow the order
#: the tasks actually run in (tests/test_workflow_task_order.py).
OPERATOR_TASK_STATES: dict[str, tuple[str, str, int]] = {
    "dataset_lint": ("preparing_dataset", "正在檢查訓練資料", 15),
    "yolo_augmentation": ("preparing_dataset", "正在進行資料增強", 20),
    "dataset_readiness": ("preparing_dataset", "正在檢查資料量", 25),
    "dataset_splitter": ("preparing_dataset", "正在切分訓練資料", 30),
    "yolo_train": ("training", "模型訓練中", 40),
    "yolo_evaluation": ("evaluating", "正在驗證模型品質", 78),
    "position_validation": ("evaluating", "正在驗證物件位置", 84),
    "batch_inference": ("evaluating", "正在測試推論結果", 88),
    "qc_summary": ("evaluating", "正在彙整品質報告", 91),
    "generate_report": ("evaluating", "正在產生訓練報告", 93),
    "deploy": ("deploying", "正在部署新模型", 95),
}


TRAIN_AND_DEPLOY = "YOLO: train and deploy"
#: A new-model job's first run: everything up to the deployment decision.
TRAIN_AND_EVALUATE = "YOLO: train and evaluate"
#: A new-model job's second run, after an engineer approved the candidate.
#: Run without collecting dependencies (``deploy`` depends on training).
DEPLOY_APPROVED_CANDIDATE = "YOLO: deploy approved candidate"

_TRAIN_AND_EVALUATE_TASKS: tuple[str, ...] = (
    "yolo_augmentation",
    "dataset_lint",
    "dataset_splitter",
    "yolo_train",
    "position_validation",
    "yolo_evaluation",
    "generate_report",
    "batch_inference",
    "qc_summary",
)

WORKFLOW_PRESETS: tuple[WorkflowPreset, ...] = (
    WorkflowPreset(
        name="YOLO: train and package",
        tasks=("dataset_splitter", "yolo_train", "artifact_bundle"),
        description="Train YOLO and create a zip that can be dropped into inference models.",
    ),
    WorkflowPreset(
        name=TRAIN_AND_DEPLOY,
        tasks=(*_TRAIN_AND_EVALUATE_TASKS, "deploy"),
        description=(
            "Augment and lint data, split by source family, train, run position "
            "and detection validation, create reports, smoke-test inference, and "
            "deploy YOLO to yolo11_inference."
        ),
    ),
    WorkflowPreset(
        name=TRAIN_AND_EVALUATE,
        tasks=_TRAIN_AND_EVALUATE_TASKS,
        description=(
            "Everything 'train and deploy' does except deploying: the result waits "
            "for an engineer's approval."
        ),
    ),
    WorkflowPreset(
        name=DEPLOY_APPROVED_CANDIDATE,
        tasks=("deploy",),
        description="Deploy the approved, already evaluated weights without retraining.",
    ),
    WorkflowPreset(
        name="YOLO: train only",
        tasks=("dataset_splitter", "yolo_train"),
        description="Train YOLO without packaging or deploying artifacts.",
    ),
    WorkflowPreset(
        name="YOLO: package existing run",
        tasks=("artifact_bundle",),
        description="Package the latest existing YOLO run without retraining.",
    ),
    WorkflowPreset(
        name="Anomalib: train and package",
        tasks=("anomalib_train", "anomalib_package"),
        description="Train an anomaly model and create an inference-ready zip.",
    ),
    WorkflowPreset(
        name="Anomalib: train only",
        tasks=("anomalib_train",),
        description="Train an Anomalib model without packaging it.",
    ),
    WorkflowPreset(
        name="Anomalib: package existing run",
        tasks=("anomalib_package",),
        description="Package the latest existing Anomalib checkpoint.",
    ),
    WorkflowPreset(
        name="Data prep only",
        tasks=("format_conversion", "dataset_lint", "yolo_augmentation", "dataset_splitter"),
        description="Prepare and validate the dataset without training.",
    ),
    WorkflowPreset(
        name="Inference smoke test",
        tasks=("batch_inference", "qc_summary"),
        description="Run batch inference and summarize results.",
    ),
)


WORKFLOW_PRESET_MAP = {preset.name: preset for preset in WORKFLOW_PRESETS}


def ordered_task_keys(task_keys: Iterable[str]) -> list[str]:
    """Return task keys in the GUI's stable display order."""

    selected = set(task_keys)
    ordered = [key for key in TASK_DISPLAY_ORDER if key in selected]
    ordered.extend(key for key in task_keys if key not in TASK_DISPLAY_ORDER)
    return ordered


def workflow_tasks(name: str) -> list[str]:
    """Return concrete task keys for a workflow preset name."""

    preset = WORKFLOW_PRESET_MAP.get(name)
    return list(preset.tasks) if preset else []
