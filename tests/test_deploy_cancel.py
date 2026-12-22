"""A stop request reaches ``deploy`` before it writes to the station, not after.

``deploy`` is the last task of a retrain, so the pipeline's own between-task
stop check no longer comes after it. A request that arrives while the gates
run must still leave the station untouched; one that arrives once files are
being written lets the deployment finish (the transaction is not interrupted).
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import picture_tool.tasks.deploy as deploy_module
from picture_tool.runtime_pair_deployment import NumericalComparison, PairVerification
from picture_tool.tasks.deploy import DeploymentCancelledError, run_deploy

STATION_CONFIG = {"weights": "old.onnx", "exposure_time": "45678", "gain": "12.5"}


def _run_dir(tmp_path: Path) -> Path:
    run_dir = tmp_path / "runs" / "train"
    weights = run_dir / "weights"
    weights.mkdir(parents=True)
    (weights / "best.pt").write_bytes(b"pt")
    (weights / "best.onnx").write_bytes(b"onnx")
    (run_dir / "runtime_export_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "runtime_format": "onnx",
                "runtime_file": "weights/best.onnx",
                "runtime_sha256": hashlib.sha256(b"onnx").hexdigest(),
                "training_weight_file": "weights/best.pt",
                "training_weight_sha256": hashlib.sha256(b"pt").hexdigest(),
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "detection_config.yaml").write_text(
        yaml.safe_dump(
            {
                "weights": "best.onnx",
                "current_product": "PCBA1",
                "current_area": "A",
                "pipeline": ["count_check", "save_results"],
                "enable_color_check": False,
            }
        ),
        encoding="utf-8",
    )
    return run_dir


def _station(tmp_path: Path) -> Path:
    station = tmp_path / "models" / "PCBA1" / "A" / "yolo"
    station.mkdir(parents=True)
    (station / "config.yaml").write_text(yaml.safe_dump(STATION_CONFIG), encoding="utf-8")
    return station


def _config(tmp_path: Path) -> dict:
    return {
        "yolo_training": {
            "project": str(tmp_path / "runs"),
            "name": "train",
            "deploy": {
                "enabled": True,
                "product": "PCBA1",
                "area": "A",
                "inference_models_dir": str(tmp_path / "models"),
                "version": "1.0.0",
                "runtime_pair_verification": {"enabled": True},
            },
        }
    }


@pytest.fixture
def verified_pair(monkeypatch):
    def verify(runtime, training, **kwargs):
        return PairVerification(
            runtime_path=runtime.resolve(),
            training_weight_path=training.resolve(),
            runtime_sha256=hashlib.sha256(runtime.read_bytes()).hexdigest(),
            training_weight_sha256=hashlib.sha256(training.read_bytes()).hexdigest(),
            input_size=640,
            comparison=NumericalComparison(
                runtime_shape=(1, 9, 8400),
                training_shape=(1, 9, 8400),
                max_abs_error=0.0001,
                mean_abs_error=0.00001,
                p99_abs_error=0.00005,
                passed=True,
            ),
        )

    monkeypatch.setattr(deploy_module, "verify_runtime_pair", verify)


def test_deploy_does_not_write_after_a_stop_request(tmp_path, verified_pair):
    _run_dir(tmp_path)
    station = _station(tmp_path)
    # Files only: deploy creates the (empty) weights folder before its gates,
    # as it always has, and every real station already has one.
    before = sorted(p.relative_to(station).as_posix() for p in station.rglob("*") if p.is_file())
    stop_event = threading.Event()
    stop_event.set()

    with pytest.raises(DeploymentCancelledError):
        run_deploy(_config(tmp_path), SimpleNamespace(stop_event=stop_event))

    assert yaml.safe_load((station / "config.yaml").read_text(encoding="utf-8")) == STATION_CONFIG
    assert not (station / "deployment_manifest.yaml").exists()
    assert sorted(p.relative_to(station).as_posix() for p in station.rglob("*") if p.is_file()) == before
    assert not (station / ".deploy.lock").exists(), "the lock is released"


def test_deploy_without_a_stop_request_still_deploys(tmp_path, verified_pair):
    _run_dir(tmp_path)
    station = _station(tmp_path)

    run_deploy(_config(tmp_path), SimpleNamespace(stop_event=threading.Event()))

    assert (station / "deployment_manifest.yaml").exists()
    assert not (station / ".deploy.lock").exists()
