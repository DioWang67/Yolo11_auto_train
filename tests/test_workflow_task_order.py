"""The order operator jobs really run in, as the pipeline resolves it.

Until 0.7.1 a retrain ran ``deploy`` before ``batch_inference``,
``qc_summary`` and ``generate_report`` (sandbox runs of 2026-12-17 and
2026-12-21 logged it): the smoke inference could not stop a deploy, and a
failure after the station's model had changed marked the job failed.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from picture_tool.config_loader import load_config
from picture_tool.gui.workflows import (
    DEPLOY_APPROVED_CANDIDATE,
    OPERATOR_TASK_STATES,
    TRAIN_AND_DEPLOY,
    TRAIN_AND_EVALUATE,
    WORKFLOW_PRESETS,
    ordered_task_keys,
    workflow_tasks,
)
from picture_tool.main_pipeline import build_task_registry
from picture_tool.pipeline.core import Pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
QC_AND_REPORT = ("batch_inference", "qc_summary", "generate_report")


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    config = load_config(REPO_ROOT / "configs" / "default_pipeline.yaml")
    return Pipeline(build_task_registry(config))


def _resolved(pipeline: Pipeline, preset_name: str, *, with_dependencies: bool = True) -> list[str]:
    """Task names in the order ``Pipeline.run`` would execute them."""
    keys = ordered_task_keys(workflow_tasks(preset_name))
    collected = pipeline._collect(keys) if with_dependencies else pipeline._requested_only(keys)
    return [task.name for task in pipeline._toposort(collected)]


def test_train_and_deploy_runs_qc_and_report_before_deploy(pipeline):
    order = _resolved(pipeline, TRAIN_AND_DEPLOY)

    assert order[-1] == "deploy", order
    for name in QC_AND_REPORT:
        assert order.index(name) < order.index("deploy"), order


def test_every_preset_with_deploy_ends_with_deploy(pipeline):
    for preset in WORKFLOW_PRESETS:
        order = _resolved(pipeline, preset.name)
        if "deploy" in order:
            assert order[-1] == "deploy", (preset.name, order)


def test_new_model_presets_keep_their_shape(pipeline):
    assert "deploy" not in _resolved(pipeline, TRAIN_AND_EVALUATE)
    assert _resolved(pipeline, DEPLOY_APPROVED_CANDIDATE, with_dependencies=False) == ["deploy"]


def test_operator_progress_never_goes_backwards(pipeline):
    """The inference station shows these percentages; they were laid out for QC before deploy."""
    order = _resolved(pipeline, TRAIN_AND_DEPLOY)
    progress = [OPERATOR_TASK_STATES[name][2] for name in order if name in OPERATOR_TASK_STATES]

    assert progress == sorted(progress), list(zip(order, progress))
