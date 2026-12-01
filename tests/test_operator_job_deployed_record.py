"""A deployed job's status names its own weights, and never another job's."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from picture_tool.operator_job import deployed_model_record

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
