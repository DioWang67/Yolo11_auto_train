"""A deployed job's status names its own weights, and never another job's."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from picture_tool.operator_job import (
    OUTCOME_CANCELLED,
    OUTCOME_DEPLOYED,
    OUTCOME_DEPLOYED_AFTER_CANCEL,
    OUTCOME_FAILED,
    OUTCOME_NO_DEPLOY_RECORD,
    decide_operator_outcome,
    deployed_model_record,
)

SHA = "a" * 64


def _manifest(models: Path, **fields: object) -> None:
    path = models / "Cable1" / "A" / "yolo" / "deployment_manifest.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(fields), encoding="utf-8")


def test_the_job_that_wrote_the_manifest_gets_its_weights(tmp_path: Path) -> None:
    _manifest(tmp_path, training_job_id="Cable1_A_v0.0.3", deployed_version="1.0.7", weight_sha256=SHA.upper())

    record = deployed_model_record(tmp_path, "Cable1", "A", "Cable1_A_v0.0.3")

    assert record == {"deployed_version": "1.0.7", "deployed_weight_sha256": SHA}


def test_a_manifest_from_another_deploy_is_not_claimed(tmp_path: Path) -> None:
    # A later deploy or an engineering import rewrote the manifest.
    _manifest(tmp_path, training_job_id="Cable1_A_v0.0.4", deployed_version="1.0.8", weight_sha256=SHA)

    assert deployed_model_record(tmp_path, "Cable1", "A", "Cable1_A_v0.0.3") == {}


@pytest.mark.parametrize(
    "fields",
    (
        {"training_job_id": "job", "deployed_version": "", "weight_sha256": SHA},
        {"training_job_id": "job", "deployed_version": "1.0.7", "weight_sha256": "not-a-hash"},
        {"training_job_id": "", "deployed_version": "1.0.7", "weight_sha256": SHA},
    ),
)
def test_an_incomplete_manifest_records_nothing(tmp_path: Path, fields: dict) -> None:
    _manifest(tmp_path, **fields)

    assert deployed_model_record(tmp_path, "Cable1", "A", "job") == {}


def test_missing_or_corrupt_manifest_records_nothing(tmp_path: Path) -> None:
    assert deployed_model_record(tmp_path, "Cable1", "A", "job") == {}

    path = tmp_path / "Cable1" / "A" / "yolo" / "deployment_manifest.yaml"
    path.parent.mkdir(parents=True)
    path.write_text("key: [unclosed", encoding="utf-8")
    assert deployed_model_record(tmp_path, "Cable1", "A", "job") == {}

    path.write_text("- a list\n", encoding="utf-8")
    assert deployed_model_record(tmp_path, "Cable1", "A", "job") == {}


@pytest.mark.parametrize(("product", "area"), ((".." , "A"), ("Cable1", "a/b"), ("Cable1", "a\\b"), ("", "A")))
def test_names_that_could_leave_the_models_directory_are_refused(tmp_path: Path, product: str, area: str) -> None:
    assert deployed_model_record(tmp_path, product, area, "job") == {}


def test_an_empty_job_id_never_matches(tmp_path: Path) -> None:
    _manifest(tmp_path, training_job_id="", deployed_version="1.0.7", weight_sha256=SHA)

    assert deployed_model_record(tmp_path, "Cable1", "A", "") == {}


# -- the job's last state follows the station, not the pipeline's exit ------------------

RECORD = {"deployed_version": "1.0.7", "deployed_weight_sha256": SHA}


@pytest.mark.parametrize(
    ("deployed", "cancel_requested", "pipeline_failed", "expected"),
    [
        (RECORD, False, False, OUTCOME_DEPLOYED),
        # A stop that came while files were written: the transaction finished.
        (RECORD, True, True, OUTCOME_DEPLOYED_AFTER_CANCEL),
        # Something failed after the station changed: the station is the truth.
        (RECORD, False, True, OUTCOME_DEPLOYED),
        ({}, True, True, OUTCOME_CANCELLED),
        ({}, True, False, OUTCOME_CANCELLED),
        ({}, False, True, OUTCOME_FAILED),
        # The pipeline ended cleanly but nothing of this job is on the station
        # (deploy switched off, or skipped): before 0.7.1 this read "deployed".
        ({}, False, False, OUTCOME_NO_DEPLOY_RECORD),
    ],
)
def test_outcome_follows_the_station_record(deployed, cancel_requested, pipeline_failed, expected) -> None:
    assert (
        decide_operator_outcome(
            deployed=deployed, cancel_requested=cancel_requested, pipeline_failed=pipeline_failed
        )
        == expected
    )


EARLIER = {"deployed_version": "1.0.6", "deployed_weight_sha256": "c" * 64}


@pytest.mark.parametrize(
    ("deployed", "pipeline_failed", "expected"),
    [
        # The same job ran before (a retry, or its handoff opened again) and its
        # manifest is still the one on the station: this run deployed nothing.
        (EARLIER, True, OUTCOME_FAILED),
        (EARLIER, False, OUTCOME_NO_DEPLOY_RECORD),
        # This run wrote a new version over its own earlier one.
        (RECORD, False, OUTCOME_DEPLOYED),
    ],
)
def test_a_record_already_there_when_the_run_started_is_not_this_runs(deployed, pipeline_failed, expected) -> None:
    assert (
        decide_operator_outcome(
            deployed=deployed,
            deployed_at_start=EARLIER,
            cancel_requested=False,
            pipeline_failed=pipeline_failed,
        )
        == expected
    )
