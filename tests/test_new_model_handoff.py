"""A new-model job: fresh weights on images an engineer picked and labelled.

The retraining handoff assumes a deployed model to continue, reviewed
production feedback, a station config and an acceptance set. A new model for
a product the station has never run has none of them, and was refused at four
separate checks before any training started. These tests pin what a new-model
job relaxes, and --- as important --- what it still refuses.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from picture_tool.station_rules import rules_sha256

from picture_tool.gui.operator_handoff import (
    JOB_KIND_NEW_MODEL,
    NEW_MODEL_BASE_WEIGHTS,
    OperatorHandoffError,
    _class_schema_hash,
    apply_handoff_to_config,
    load_operator_handoff,
    materialize_job_dataset_snapshot,
)

CLASSES = ["Red", "Green", "Blue"]
JOB_ID = "nm-20261201-0001"


def _workspace(tmp_path: Path) -> dict[str, Path]:
    (tmp_path / "workspace.yaml").write_text(
        """\
schema_version: 1
projects:
  training: train
  inference: inference
paths:
  training_data: train/data
  inference_models: inference/models
  station_data: station_data
  inference_results: Result
  inference_artifacts: artifacts/inference
""",
        encoding="utf-8",
    )
    paths = {
        "training_root": tmp_path / "train",
        "training_data": tmp_path / "train" / "data",
        "models": tmp_path / "inference" / "models",
        "station_data": tmp_path / "station_data",
        "inference_root": tmp_path / "inference",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _new_model_job(
    paths: dict[str, Path],
    *,
    product: str = "Widget",
    area: str = "A",
    images: int = 3,
    payload_overrides: dict | None = None,
    target_overrides: dict | None = None,
) -> Path:
    """Lay a job out the way the inference GUI does and write its handoff."""
    data_root = paths["training_data"] / "new_models" / JOB_ID
    dataset = data_root / product / area
    image_dir = dataset / "raw" / "images"
    label_dir = dataset / "raw" / "labels"
    metadata = dataset / "metadata"
    for folder in (image_dir, label_dir, metadata):
        folder.mkdir(parents=True, exist_ok=True)
    rows = ["sample_id,output_image,output_label,annotation_status,product,area"]
    sample_ids = []
    for index in range(images):
        sample_id = f"{product}_{area}_{index:04d}"
        image = image_dir / f"{sample_id}.jpg"
        label = label_dir / f"{sample_id}.txt"
        image.write_bytes(f"image-{index}".encode())
        label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        rows.append(f"{sample_id},{image},{label},verified_annotation,{product},{area}")
        sample_ids.append(sample_id)
    (metadata / "review_dataset_manifest.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    job_dir = data_root / ".operator_handoff" / "jobs" / JOB_ID
    job_dir.mkdir(parents=True)
    target = {
        "product": product,
        "area": area,
        "dataset_root": str(dataset.resolve()),
        "ready_count": images,
        "total_ready_count": images,
        "pending_count": 0,
        "sample_ids": sample_ids,
        "pending_sample_ids": [],
        "class_names": CLASSES,
        "class_schema_hash": _class_schema_hash(tuple(CLASSES)),
        "class_contract_required": True,
    }
    target.update(target_overrides or {})
    payload = {
        "schema_version": 6,
        "job_kind": JOB_KIND_NEW_MODEL,
        "job_id": JOB_ID,
        "data_root": str(data_root.resolve()),
        "status_path": str((job_dir / "status.json").resolve()),
        "inference_models_dir": str(paths["models"].resolve()),
        "inference_station_data_dir": str(paths["station_data"].resolve()),
        "inference_project_root": str(paths["inference_root"].resolve()),
        "ready_count": images,
        "pending_count": 0,
        "training_options": {
            "epochs": 80,
            "augmentations_per_image": 10,
            "batch": 8,
            "imgsz": 640,
            "position_training_mode": "auto",
            "position_activation": "preserve",
        },
        "targets": [target],
    }
    payload.update(payload_overrides or {})
    # Since schema 7 the inference side sends the rules a deployed product runs.
    station_config = paths["models"] / product / area / "yolo" / "config.yaml"
    if station_config.is_file() and "station_rules" not in target:
        config = yaml.safe_load(station_config.read_text(encoding="utf-8")) or {}
        target["station_rules"] = {"source": "live_config", "sha256": rules_sha256(config), "config": config}
    handoff = job_dir / "handoff.json"
    handoff.write_text(json.dumps(payload), encoding="utf-8")
    return handoff


def _deploy_station(paths, *, product="Cable1", area="A", position_enabled: bool | None):
    station = paths["models"] / product / area / "yolo"
    (station / "weights").mkdir(parents=True)
    (station / "weights" / "current.onnx").write_bytes(b"deployed")
    config = {"weights": f"models/{product}/{area}/yolo/weights/current.onnx"}
    if position_enabled is not None:
        config["position_config"] = {product: {area: {"enabled": position_enabled}}}
    (station / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _load(paths, handoff):
    return load_operator_handoff(handoff, training_root=paths["training_root"])


# -- a product the station has never run ----------------------------------------


def test_a_new_product_trains_from_the_base_weights_with_its_own_classes(tmp_path):
    paths = _workspace(tmp_path)
    handoff = _load(paths, _new_model_job(paths))

    prepared = apply_handoff_to_config(
        {"yolo_training": {"class_names": ["Black", "Green"], "freeze": 10, "lr0": 0.0005}},
        handoff,
    )
    training = prepared["yolo_training"]

    assert handoff.is_new_model
    assert training["model"] == NEW_MODEL_BASE_WEIGHTS
    assert training["class_names"] == CLASSES
    assert "freeze" not in training and "lr0" not in training
    # Colour and left-right order are the class signal on these stations.
    assert training["hsv_h"] == training["hsv_s"] == training["hsv_v"] == 0.0
    assert training["fliplr"] == 0.0
    assert training["epochs"] == 80


def test_a_new_products_images_are_not_all_forced_into_training(tmp_path):
    """Every image is the job's evidence; some must be left to test it on."""
    paths = _workspace(tmp_path)
    handoff = _load(paths, _new_model_job(paths))

    prepared = apply_handoff_to_config({"yolo_training": {}}, handoff)

    assert prepared["train_test_split"]["force_train_sample_ids"] == []


def test_a_new_product_needs_no_station_config_acceptance_set_or_champion(tmp_path):
    """The four checks that refused it before training: all answered for a new product."""
    paths = _workspace(tmp_path)
    handoff = _load(paths, _new_model_job(paths))

    prepared = apply_handoff_to_config({"yolo_training": {}}, handoff)
    training = prepared["yolo_training"]
    gate = prepared["yolo_evaluation"]["gate"]

    assert training["position_validation"]["enabled"] is False
    assert training["deploy"]["position_contract_policy"] == "validate_candidate"
    assert training["deploy"]["acceptance_gate"] == {"enabled": False}
    assert gate["require_baseline"] is False
    assert "baseline_weights" not in gate
    # The absolute floors still apply.
    assert gate["enabled"] is True
    assert gate["min_precision"] >= 0.8 and gate["min_recall"] >= 0.9


# -- an existing product, started over ----------------------------------------------


def test_starting_an_existing_product_over_must_still_beat_its_model(tmp_path):
    paths = _workspace(tmp_path)
    _deploy_station(paths, position_enabled=False)
    handoff = _load(paths, _new_model_job(paths, product="Cable1"))

    prepared = apply_handoff_to_config({"yolo_training": {}}, handoff)
    gate = prepared["yolo_evaluation"]["gate"]

    assert prepared["yolo_training"]["model"] == NEW_MODEL_BASE_WEIGHTS
    assert gate["require_baseline"] is True
    assert gate["baseline_weights"].endswith("current.onnx")
    assert prepared["yolo_training"]["deploy"]["position_contract_policy"] == (
        "preserve_disabled_station"
    )


def test_an_existing_products_acceptance_set_still_applies(tmp_path):
    paths = _workspace(tmp_path)
    _deploy_station(paths, position_enabled=False)
    acceptance = paths["station_data"] / "acceptance" / "Cable1" / "A"
    acceptance.mkdir(parents=True)
    handoff = _load(paths, _new_model_job(paths, product="Cable1"))

    # Present but empty is refused, exactly as for a retrain.
    with pytest.raises(OperatorHandoffError, match="no snapshots"):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


def test_a_station_with_position_detection_on_is_refused_before_training(tmp_path):
    """Its gate needs golden samples only the retraining review collects."""
    paths = _workspace(tmp_path)
    _deploy_station(paths, position_enabled=True)
    handoff = _load(paths, _new_model_job(paths, product="Cable1"))

    with pytest.raises(OperatorHandoffError, match="new_model_preflight_failed"):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


# -- what the loader still refuses --------------------------------------------------


def test_an_unknown_job_kind_is_refused(tmp_path):
    paths = _workspace(tmp_path)
    handoff = _new_model_job(paths, payload_overrides={"job_kind": "something"})

    with pytest.raises(OperatorHandoffError, match="job_kind"):
        _load(paths, handoff)


def test_a_new_model_job_needs_its_class_names(tmp_path):
    paths = _workspace(tmp_path)
    handoff = _new_model_job(
        paths,
        target_overrides={"class_names": [], "class_schema_hash": "", "class_contract_required": False},
    )

    with pytest.raises(OperatorHandoffError, match="class names"):
        _load(paths, handoff)


def test_a_retrain_handoff_without_job_kind_is_still_a_retrain(tmp_path):
    paths = _workspace(tmp_path)
    handoff = _new_model_job(paths, payload_overrides={"job_kind": None})

    assert not _load(paths, handoff).is_new_model


# -- the dataset -----------------------------------------------------------------------


def test_the_snapshot_holds_exactly_the_jobs_images(tmp_path):
    """Kept apart from data/<product>/<area>, so retraining data never mixes in."""
    paths = _workspace(tmp_path)
    legacy = paths["training_data"] / "Widget" / "A" / "raw" / "images"
    legacy.mkdir(parents=True)
    (legacy / "old.jpg").write_bytes(b"old")
    handoff = _load(paths, _new_model_job(paths, images=4))

    snapshot = materialize_job_dataset_snapshot(handoff)

    images = sorted(p.name for p in (snapshot.selected_target.dataset_root / "raw" / "images").iterdir())
    assert images == [f"Widget_A_{index:04d}.jpg" for index in range(4)]
    assert snapshot.is_new_model


def test_an_interrupted_new_model_resumes_from_the_projects_runs(tmp_path):
    """Regression: the lookup used data/new_models/runs, so a retry always started over."""
    from picture_tool.gui.operator_handoff import _training_runs_root

    paths = _workspace(tmp_path)
    handoff = _load(paths, _new_model_job(paths))

    assert _training_runs_root(handoff) == (paths["training_root"] / "runs").resolve()


def test_a_new_products_runtime_config_is_its_own_not_cable1s(tmp_path):
    """Regression: the default preset's sequence, items and colour check leaked in."""
    paths = _workspace(tmp_path)
    handoff = _load(paths, _new_model_job(paths, images=4))
    labels = handoff.selected_target.dataset_root / "raw" / "labels"
    for index, label in enumerate(sorted(labels.glob("*.txt"))):
        # Red twice and Green once per image; one image also shows a Blue.
        extra = "2 0.1 0.1 0.1 0.1\n" if index == 0 else ""
        label.write_text("0 0.5 0.5 0.1 0.1\n0 0.6 0.5 0.1 0.1\n1 0.7 0.5 0.1 0.1\n" + extra, encoding="utf-8")
    preset = {
        "yolo_training": {
            "export_detection_config": {
                "expected_items": {"project": {"A": ["Red", "Green", "Orange", "Yellow", "Black", "Black"]}},
                "pipeline": ["color_check", "count_check", "sequence_check", "save_results"],
                "steps": {"sequence_check": {"expected": ["Red", "Green"]}},
                "enable_color_check": True,
                "color_checker_type": "stats",
                "color_model_path": "color_stats.json",
            }
        }
    }

    export = apply_handoff_to_config(preset, handoff)["yolo_training"]["export_detection_config"]

    assert export["expected_items"] == {"Widget": {"A": ["Red", "Red", "Green"]}}
    assert export["pipeline"] == ["count_check", "save_results"]
    assert "sequence_check" not in export["steps"]
    assert export["enable_color_check"] is False
    assert "color_model_path" not in export


def test_an_existing_products_runtime_config_is_left_to_its_preset(tmp_path):
    paths = _workspace(tmp_path)
    _deploy_station(paths, position_enabled=False)
    handoff = _load(paths, _new_model_job(paths, product="Cable1"))
    preset = {"yolo_training": {"export_detection_config": {"pipeline": ["color_check"], "enable_color_check": True}}}

    export = apply_handoff_to_config(preset, handoff)["yolo_training"]["export_detection_config"]

    assert export["pipeline"] == ["color_check"] and export["enable_color_check"] is True


def test_new_product_needs_no_rules(tmp_path):
    paths = _workspace(tmp_path)
    handoff = _load(paths, _new_model_job(paths, product="Widget"))

    deploy = apply_handoff_to_config({"yolo_training": {}}, handoff)["yolo_training"]["deploy"]

    assert deploy["operator_job"] is True
    assert "station_rules" not in deploy
