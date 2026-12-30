import hashlib
import json
from pathlib import Path

import pytest
import yaml

from picture_tool.gui.operator_handoff import (
    OperatorHandoffError,
    _find_completed_job_checkpoint,
    _find_incomplete_job_checkpoint,
    apply_handoff_to_config,
    find_deployed_runtime_weight,
    load_operator_handoff,
    materialize_job_dataset_snapshot,
    resolve_latest_operator_handoff,
)
from picture_tool.path_resolver import resolve_project_paths
from picture_tool.station_rules import rules_sha256


def _create_dataset(root: Path, product: str = "Cable1", area: str = "A") -> Path:
    return _create_dataset_at_data_root(root / "data", product=product, area=area)


def _create_dataset_at_data_root(
    data_root: Path,
    *,
    product: str = "Cable1",
    area: str = "A",
) -> Path:
    dataset = data_root / product / area
    (dataset / "raw" / "images").mkdir(parents=True, exist_ok=True)
    (dataset / "raw" / "labels").mkdir(parents=True, exist_ok=True)
    metadata = dataset / "metadata"
    metadata.mkdir(parents=True)
    (metadata / "review_dataset_manifest.csv").write_text(
        "output_image,output_label,annotation_status\n",
        encoding="utf-8",
    )
    return dataset


def _station_rules_for(config: dict) -> dict:
    """What the inference side sends for a deployed station since schema 7."""
    return {"source": "live_config", "sha256": rules_sha256(config), "config": config}


def _write_handoff(
    training_root: Path,
    *,
    product: str = "Cable1",
    area: str = "A",
    dataset_root: Path | None = None,
    models_dir: Path | None = None,
    targets: list[dict] | None = None,
) -> Path:
    training_root.mkdir(parents=True, exist_ok=True)
    (training_root / "data").mkdir(exist_ok=True)
    if dataset_root is not None:
        dataset = dataset_root
    elif targets:
        dataset = Path(targets[0]["dataset_root"])
    else:
        dataset = _create_dataset(training_root, product, area)
    inference_models = models_dir or training_root.parent / "inference" / "models"
    inference_models.mkdir(parents=True, exist_ok=True)
    deployed_weights = inference_models / product / area / "yolo" / "weights"
    deployed_weights.mkdir(parents=True, exist_ok=True)
    (deployed_weights / "best.pt").write_bytes(b"deployed-model")
    station_config = {"position_config": {product: {area: {"enabled": False}}}}
    (deployed_weights.parent / "config.yaml").write_text(
        yaml.safe_dump(station_config),
        encoding="utf-8",
    )
    path = training_root / "handoff.json"
    payload = {
        "schema_version": 1,
        "data_root": str((training_root / "data").resolve()),
        "inference_models_dir": str(inference_models.resolve()),
        "ready_count": 3,
        "pending_count": 2,
        "targets": targets
        or [
            {
                "product": product,
                "area": area,
                "dataset_root": str(dataset.resolve()),
                "ready_count": 3,
                "pending_count": 2,
                "station_rules": _station_rules_for(station_config),
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_handoff_prepares_split_train_and_safe_deploy(tmp_path, monkeypatch):
    training_root = tmp_path / "train"
    path = _write_handoff(training_root)
    base = {"yolo_training": {"epochs": 20}}
    monkeypatch.chdir(training_root)

    handoff = load_operator_handoff(path, training_root=training_root)
    prepared = apply_handoff_to_config(base, handoff)

    assert base == {"yolo_training": {"epochs": 20}}
    assert Path(prepared["yolo_training"]["dataset_dir"]).parts[-3:] == (
        "Cable1",
        "A",
        "split",
    )
    deploy = prepared["yolo_training"]["deploy"]
    assert deploy["enabled"] is True
    assert deploy["product"] == "Cable1"
    assert deploy["area"] == "A"
    assert deploy["preserve_station_settings"] is True
    assert deploy["position_activation"] == "preserve"
    assert deploy["runtime_pair_verification"]["enabled"] is True
    assert deploy["force"] is False
    assert prepared["yolo_training"]["export_onnx"] == {
        "enabled": True,
        "weights_name": "best.pt",
    }
    assert prepared["yolo_training"]["export_detection_config"][
        "weights_name"
    ] == "best.onnx"
    position = prepared["yolo_training"]["position_validation"]
    assert position["calibration_source"] == "labels"
    assert position["calibration_min_samples"] == 3
    assert position["calibration_require_all_classes"] is True
    assert position["gate"]["enabled"] is False
    assert position["gate"]["min_ok_samples"] == 10
    assert position["gate"]["max_ok_false_reject_rate"] == 0.0
    assert position["gate"]["require_disjoint_calibration"] is True
    assert Path(prepared["yolo_training"]["model"]).name == "best.pt"
    assert prepared["dataset_readiness"]["require_review_manifest"] is True
    assert prepared["dataset_readiness"]["min_instances_per_class"] == 5
    assert prepared["dataset_readiness"]["min_images_per_split"] == {
        "train": 3,
        "val": 5,
        "test": 10,
    }
    assert prepared["dataset_readiness"]["min_test_instances_per_class"] == 5
    assert prepared["qc_summary"]["output_path"].endswith(
        "runs/project/quality/qc_summary.json"
    )
    assert prepared["yolo_evaluation"]["split"] == "test"
    assert prepared["yolo_evaluation"]["conf"] == 0.4
    augmentation = prepared["yolo_augmentation"]
    assert prepared["operator_handoff"]["source_stage"] == "raw"
    assert prepared["operator_handoff"]["split_source_stage"] == "processed"
    assert augmentation["augmentation"]["num_images"] == 20
    assert augmentation["augmentation"]["include_originals"] is True
    assert augmentation["processing"]["debug_mode"] is False
    assert "hue" not in augmentation["augmentation"]["operations"]
    resolved = resolve_project_paths(prepared, "Cable1,A")
    dataset_root = training_root / "data" / "Cable1" / "A"
    assert Path(resolved["train_test_split"]["input"]["image_dir"]) == (
        dataset_root / "processed" / "images"
    )
    assert Path(resolved["train_test_split"]["input"]["label_dir"]) == (
        dataset_root / "processed" / "labels"
    )
    assert Path(resolved["qc_summary"]["output_path"]) == (
        Path("runs") / "Cable1" / "A" / "quality" / "qc_summary.json"
    )
    resolved_position = resolved["yolo_training"]["position_validation"]
    assert Path(resolved_position["golden_manifest_path"]) == (
        dataset_root / "metadata" / "review_dataset_manifest.csv"
    )
    assert Path(resolved_position["golden_manifest_image_dir"]) == (
        dataset_root / "split" / "test" / "images"
    )


def test_handoff_skips_position_gate_when_station_is_disabled_and_no_goldens(
    tmp_path, monkeypatch
):
    training_root = tmp_path / "train"
    path = _write_handoff(training_root)
    handoff = load_operator_handoff(path, training_root=training_root)
    target = handoff.selected_target
    station_config = (
        handoff.inference_models_dir
        / target.product
        / target.area
        / "yolo"
        / "config.yaml"
    )
    station_config.parent.mkdir(parents=True, exist_ok=True)
    station_config.write_text(
        yaml.safe_dump(
            {
                "position_config": {
                    target.product: {
                        target.area: {
                            "enabled": False,
                            "mode": "center",
                            "tolerance": 28.0,
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(training_root)

    prepared = apply_handoff_to_config({"yolo_training": {}}, handoff)

    position = prepared["yolo_training"]["position_validation"]
    deploy = prepared["yolo_training"]["deploy"]
    assert prepared["operator_feedback"]["position_golden_count"] == 0
    assert position["enabled"] is False
    assert position["gate"]["enabled"] is False
    assert deploy["position_contract_policy"] == "preserve_disabled_station"


def test_resume_checkpoint_must_belong_to_the_same_job_snapshot(
    tmp_path, monkeypatch
):
    training_root = tmp_path / "train"
    path = _write_handoff(training_root)
    monkeypatch.chdir(training_root)
    handoff = load_operator_handoff(path, training_root=training_root)
    target = handoff.selected_target

    matching_run = training_root / "runs" / "Cable1" / "A" / "train3"
    (matching_run / "weights").mkdir(parents=True)
    checkpoint = matching_run / "weights" / "last.pt"
    checkpoint.write_bytes(b"checkpoint")
    (matching_run / "weights" / "best.pt").write_bytes(b"best")
    (matching_run / "args.yaml").write_text(
        yaml.safe_dump(
            {
                "data": str((target.dataset_root / "split" / "data.yaml").resolve()),
                "epochs": 20,
            }
        ),
        encoding="utf-8",
    )
    (matching_run / "results.csv").write_text(
        "epoch,metric\n1,0.1\n2,0.2\n",
        encoding="utf-8",
    )

    unrelated_run = training_root / "runs" / "Cable1" / "A" / "train4"
    (unrelated_run / "weights").mkdir(parents=True)
    (unrelated_run / "weights" / "last.pt").write_bytes(b"other")
    (unrelated_run / "args.yaml").write_text(
        yaml.safe_dump({"data": str(tmp_path / "other" / "data.yaml"), "epochs": 20}),
        encoding="utf-8",
    )
    (unrelated_run / "results.csv").write_text(
        "epoch,metric\n1,0.1\n10,0.2\n",
        encoding="utf-8",
    )

    resume = _find_incomplete_job_checkpoint(
        handoff,
        configured_epochs=20,
    )
    assert resume is not None
    assert resume.path == checkpoint.resolve()
    assert resume.completed_epochs == 2
    assert resume.native_resume is False

    (matching_run / "last_run_metadata.json").write_text(
        json.dumps({"trained_at": "2026-07-27T16:03:28+08:00"}),
        encoding="utf-8",
    )

    assert (
        _find_incomplete_job_checkpoint(
            handoff,
            configured_epochs=20,
        )
        is None
    )
    assert _find_completed_job_checkpoint(
        handoff,
        configured_epochs=20,
    ) == (matching_run / "weights" / "best.pt").resolve()


def test_handoff_rejects_dataset_outside_training_data(tmp_path):
    training_root = tmp_path / "train"
    outside = tmp_path / "outside"
    path = _write_handoff(training_root, dataset_root=outside)

    with pytest.raises(OperatorHandoffError, match="outside handoff data root"):
        load_operator_handoff(path, training_root=training_root)


def test_handoff_rejects_missing_inference_models_directory(tmp_path):
    training_root = tmp_path / "train"
    path = _write_handoff(training_root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["inference_models_dir"] = str(tmp_path / "missing-models")
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(OperatorHandoffError, match="models directory not found"):
        load_operator_handoff(path, training_root=training_root)


def test_handoff_rejects_incomplete_trainable_dataset(tmp_path):
    training_root = tmp_path / "train"
    incomplete = training_root / "data" / "Cable1" / "A"
    incomplete.mkdir(parents=True)
    path = _write_handoff(training_root, dataset_root=incomplete)

    with pytest.raises(OperatorHandoffError, match="dataset is incomplete"):
        load_operator_handoff(path, training_root=training_root)


def test_handoff_requires_exactly_one_trainable_target(tmp_path):
    training_root = tmp_path / "train"
    first = _create_dataset(training_root, "Cable1", "A")
    second = _create_dataset(training_root, "Cable1", "B")
    targets = [
        {
            "product": "Cable1",
            "area": area,
            "dataset_root": str(dataset.resolve()),
            "ready_count": 1,
            "pending_count": 0,
        }
        for area, dataset in (("A", first), ("B", second))
    ]
    path = _write_handoff(training_root, targets=targets)

    with pytest.raises(OperatorHandoffError, match="exactly one trainable"):
        load_operator_handoff(path, training_root=training_root)


def test_retrain_uses_handoff_class_names_even_when_pipeline_lists_cable1(tmp_path, monkeypatch):
    training_root = tmp_path / "train"
    path = _write_handoff(training_root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 2
    payload["targets"][0].update(
        {
            "class_names": ["Black", "Red"],
            "observed_class_map": {"0": "Black", "1": "Red"},
            "class_contract_required": True,
        }
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.chdir(training_root)

    handoff = load_operator_handoff(path, training_root=training_root)

    # The pipeline presets list Cable1's colours; the station's model decides.
    prepared = apply_handoff_to_config(
        {"yolo_training": {"class_names": ["Black", "Green", "Orange", "Red", "Yellow"]}},
        handoff,
    )

    assert prepared["yolo_training"]["class_names"] == ["Black", "Red"]


def test_handoff_enables_evaluation_gate_for_matching_classes(tmp_path, monkeypatch):
    training_root = tmp_path / "train"
    path = _write_handoff(training_root)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["schema_version"] = 2
    payload["targets"][0].update(
        {
            "class_names": ["Black", "Red"],
            "observed_class_map": {"0": "Black", "1": "Red"},
            "class_contract_required": True,
        }
    )
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.chdir(training_root)

    handoff = load_operator_handoff(path, training_root=training_root)
    prepared = apply_handoff_to_config(
        {"yolo_training": {"class_names": ["Black", "Red"]}}, handoff
    )

    assert prepared["yolo_evaluation"]["gate"]["enabled"] is True
    assert prepared["yolo_evaluation"]["gate"]["min_recall"] == 0.9
    assert prepared["yolo_evaluation"]["gate"]["require_baseline"] is True
    assert prepared["yolo_evaluation"]["gate"]["compare_on_same_dataset"] is True


def _write_schema3_handoff(
    training_root: Path,
    *,
    pending_sample_ids: list[str] | None = None,
    data_root: Path | None = None,
) -> Path:
    resolved_data_root = (data_root or training_root / "data").resolve()
    dataset = _create_dataset_at_data_root(resolved_data_root)
    image = dataset / "raw" / "images" / "sample.jpg"
    label = dataset / "raw" / "labels" / "sample.txt"
    image.write_bytes(b"original-image")
    label.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    (dataset / "metadata" / "review_dataset_manifest.csv").write_text(
        "sample_id,output_image,output_label,annotation_status\n"
        f"ready1,{image},{label},verified_annotation\n",
        encoding="utf-8",
    )
    models = training_root.parent / "inference" / "models"
    weights = models / "Cable1" / "A" / "yolo" / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    (weights / "best.pt").write_bytes(b"model")
    station_config = {"position_config": {"Cable1": {"A": {"enabled": False}}}}
    (weights.parent / "config.yaml").write_text(
        yaml.safe_dump(station_config),
        encoding="utf-8",
    )
    job_id = "20260715T120000Z-testjob"
    job_dir = resolved_data_root / ".operator_handoff" / "jobs" / job_id
    job_dir.mkdir(parents=True)
    handoff = job_dir / "handoff.json"
    status = job_dir / "status.json"
    payload = {
        "schema_version": 3,
        "job_id": job_id,
        "created_at": "2026-07-15T12:00:00+00:00",
        "data_root": str(resolved_data_root),
        "status_path": str(status.resolve()),
        "inference_models_dir": str(models.resolve()),
        "ready_count": 1,
        "pending_count": len(pending_sample_ids or []),
        "targets": [
            {
                "product": "Cable1",
                "area": "A",
                "dataset_root": str(dataset.resolve()),
                "ready_count": 1,
                "total_ready_count": 1,
                "pending_count": len(pending_sample_ids or []),
                "sample_ids": ["ready1", *(pending_sample_ids or [])],
                "pending_sample_ids": pending_sample_ids or [],
                "station_rules": _station_rules_for(station_config),
                "class_names": ["Black"],
                "class_schema_hash": hashlib.sha256(
                    json.dumps(
                        ["Black"], ensure_ascii=False, separators=(",", ":")
                    ).encode("utf-8")
                ).hexdigest(),
                "class_contract_required": True,
            }
        ],
    }
    handoff.write_text(json.dumps(payload), encoding="utf-8")
    status.write_text("{}", encoding="utf-8")
    return handoff


def test_schema3_handoff_rejects_corrupted_class_contract_hash(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    payload["targets"][0]["class_schema_hash"] = "0" * 64
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(OperatorHandoffError, match="checksum"):
        load_operator_handoff(handoff_path, training_root=training_root)


def test_latest_operator_handoff_resolves_immutable_resumable_job(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    operator_root = training_root / "data" / ".operator_handoff"
    latest_path = operator_root / "latest.json"
    latest_path.write_text(handoff_path.read_text(encoding="utf-8"), encoding="utf-8")
    (handoff_path.parent / "status.json").write_text(
        json.dumps({"state": "queued"}), encoding="utf-8"
    )

    resolved = resolve_latest_operator_handoff(training_root)

    assert resolved == handoff_path.resolve()


def test_latest_operator_handoff_rejects_terminal_job(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    operator_root = training_root / "data" / ".operator_handoff"
    (operator_root / "latest.json").write_text(
        handoff_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (handoff_path.parent / "status.json").write_text(
        json.dumps({"state": "deployed"}), encoding="utf-8"
    )

    with pytest.raises(OperatorHandoffError, match="already terminal"):
        resolve_latest_operator_handoff(training_root)


def test_schema3_handoff_counts_only_its_own_pending_samples(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(
        training_root, pending_sample_ids=["job-pending"]
    )
    pending_manifest = (
        training_root / "data" / "Cable1" / "A" / "review_pending" / "manifest.csv"
    )
    pending_manifest.parent.mkdir(parents=True)
    pending_manifest.write_text(
        "sample_id\njob-pending\nother-job-pending\n", encoding="utf-8"
    )

    first = load_operator_handoff(handoff_path, training_root=training_root)
    pending_manifest.write_text("sample_id\nother-job-pending\n", encoding="utf-8")
    ready_manifest = (
        training_root
        / "data"
        / "Cable1"
        / "A"
        / "metadata"
        / "review_dataset_manifest.csv"
    )
    with ready_manifest.open("a", encoding="utf-8") as handle:
        handle.write("job-pending,,,verified_annotation\n")
    completed = load_operator_handoff(handoff_path, training_root=training_root)

    assert first.selected_target.pending_count == 1
    assert completed.selected_target.pending_count == 0


def test_schema3_handoff_rejects_unaccounted_job_sample(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(
        training_root, pending_sample_ids=["job-pending"]
    )
    pending_manifest = (
        training_root / "data" / "Cable1" / "A" / "review_pending" / "manifest.csv"
    )
    pending_manifest.parent.mkdir(parents=True)
    pending_manifest.write_text("sample_id\n", encoding="utf-8")

    with pytest.raises(OperatorHandoffError, match="missing from both"):
        load_operator_handoff(handoff_path, training_root=training_root)


def test_handoff_colour_safe_recipe_is_forwarded_to_ultralytics(
    tmp_path: Path,
) -> None:
    """The recipe has to survive the trainer's parsing, not only the config.

    The recipe below always sat in the prepared config and was asserted
    there, while the trainer forwarded none of it --- every operator run
    trained with Ultralytics' default colour jitter.
    """
    from picture_tool.train.yolo_trainer import _parse_yolo_config

    training_root = tmp_path / "train"
    handoff = load_operator_handoff(
        _write_schema3_handoff(training_root), training_root=training_root
    )
    prepared = apply_handoff_to_config(
        {"yolo_training": {"class_names": ["Black"]}},
        materialize_job_dataset_snapshot(handoff),
    )

    assert _parse_yolo_config(prepared)["augmentation"] == {
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "erasing": 0.0,
    }


def test_schema3_snapshot_is_immutable_and_used_by_training_config(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    original_handoff = handoff_path.read_bytes()
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    snapshot_handoff = materialize_job_dataset_snapshot(handoff)
    source_image = (
        handoff.selected_target.dataset_root / "raw" / "images" / "sample.jpg"
    )
    source_label = (
        handoff.selected_target.dataset_root / "raw" / "labels" / "sample.txt"
    )
    source_image.write_bytes(b"changed-after-snapshot")
    source_label.write_text("", encoding="utf-8")
    snapshot = snapshot_handoff.selected_target.dataset_root
    prepared = apply_handoff_to_config(
        {"yolo_training": {"class_names": ["Black"]}}, snapshot_handoff
    )

    assert (
        snapshot / "raw" / "images" / "sample.jpg"
    ).read_bytes() == b"original-image"
    assert (
        (snapshot / "raw" / "labels" / "sample.txt")
        .read_text(encoding="utf-8")
        .startswith("0 ")
    )
    assert Path(prepared["train_test_split"]["input"]["image_dir"]).is_relative_to(
        handoff_path.parent / "dataset"
    )
    assert prepared["yolo_training"]["epochs"] == 20
    assert prepared["yolo_training"]["optimizer"] == "AdamW"
    assert prepared["yolo_training"]["lr0"] == 0.0005
    assert prepared["yolo_training"]["freeze"] == 10
    assert prepared["yolo_training"]["mosaic"] == 0.0
    assert prepared["yolo_training"]["fliplr"] == 0.0
    assert prepared["yolo_training"]["hsv_h"] == 0.0
    assert prepared["yolo_training"]["scale"] == 0.0
    assert Path(prepared["yolo_augmentation"]["input"]["image_dir"]).is_relative_to(
        handoff_path.parent / "dataset"
    )
    assert Path(
        prepared["yolo_augmentation"]["output"]["image_dir"]
    ).is_relative_to(handoff_path.parent / "dataset")
    assert prepared["train_test_split"]["minimum_source_groups"] == {
        "val": 5,
        "test": 10,
    }
    assert handoff_path.read_bytes() == original_handoff


def test_snapshot_preflight_blocks_conflicting_human_labels_and_writes_report(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    dataset = training_root / "data" / "Cable1" / "A"
    duplicate_image = dataset / "raw" / "images" / "duplicate.jpg"
    duplicate_label = dataset / "raw" / "labels" / "duplicate.txt"
    duplicate_image.write_bytes(b"original-image")
    duplicate_label.write_text("0 0.4 0.5 0.2 0.2\n", encoding="utf-8")
    manifest = dataset / "metadata" / "review_dataset_manifest.csv"
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write(
            f"ready2,{duplicate_image},{duplicate_label},verified_annotation\n"
        )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(OperatorHandoffError, match="No canonical sample was selected"):
        materialize_job_dataset_snapshot(handoff)

    report_path = handoff_path.parent / "dataset_conflict_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["safe"] is False
    assert report["conflicts"][0]["reason"] == "conflicting_human_labels"
    assert not (handoff_path.parent / "dataset").exists()


def test_snapshot_canonicalizes_human_over_ai_without_mutating_source(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    dataset = training_root / "data" / "Cable1" / "A"
    duplicate_image = dataset / "raw" / "images" / "duplicate.jpg"
    duplicate_label = dataset / "raw" / "labels" / "duplicate.txt"
    duplicate_image.write_bytes(b"original-image")
    duplicate_label.write_text("0 0.4 0.5 0.2 0.2\n", encoding="utf-8")
    manifest = dataset / "metadata" / "review_dataset_manifest.csv"
    with manifest.open("a", encoding="utf-8") as handle:
        handle.write(
            f"ready2,{duplicate_image},{duplicate_label},verified_snapshot\n"
        )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    snapshot_handoff = materialize_job_dataset_snapshot(handoff)

    snapshot = snapshot_handoff.selected_target.dataset_root
    assert len(list((snapshot / "raw" / "images").iterdir())) == 1
    assert len(list((snapshot / "raw" / "labels").iterdir())) == 1
    assert duplicate_image.is_file()
    assert duplicate_label.is_file()
    audit_path = handoff_path.parent / "dataset_deduplication_audit.json"
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    selection = audit["canonical_selections"][0]
    assert selection["kept_sample"] == "ready1"
    assert selection["excluded_sample"] == "ready2"
    snapshot_manifest = json.loads(
        (handoff_path.parent / "dataset_snapshot.json").read_text(encoding="utf-8")
    )
    assert snapshot_manifest["canonical_selection_count"] == 1


def test_schema4_training_options_are_applied_to_augmentation_and_yolo(tmp_path):
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 4
    payload["training_options"] = {
        "epochs": 80,
        "augmentations_per_image": 7,
        "batch": 4,
        "imgsz": 960,
    }
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")

    handoff = load_operator_handoff(handoff_path, training_root=training_root)
    prepared = apply_handoff_to_config(
        {"yolo_training": {"class_names": ["Black"]}}, handoff
    )

    assert handoff.training_options.epochs == 80
    assert prepared["yolo_training"]["epochs"] == 80
    assert prepared["yolo_training"]["batch"] == 4
    assert prepared["yolo_training"]["imgsz"] == 960
    assert prepared["yolo_evaluation"]["imgsz"] == 960
    assert prepared["yolo_augmentation"]["augmentation"]["num_images"] == 7
    assert prepared["yolo_augmentation"]["augmentation"]["target_size"] == 960


def test_schema4_rejects_missing_or_unsafe_training_options(tmp_path):
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 4
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(OperatorHandoffError, match="missing training_options"):
        load_operator_handoff(handoff_path, training_root=training_root)

    payload["training_options"] = {
        "epochs": 80,
        "augmentations_per_image": 99,
        "batch": 4,
        "imgsz": 960,
    }
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(OperatorHandoffError, match="augmentations_per_image"):
        load_operator_handoff(handoff_path, training_root=training_root)

    payload["training_options"] = {
        "epochs": 80,
        "augmentations_per_image": 7,
        "batch": 4,
    }
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(OperatorHandoffError, match="missing training option"):
        load_operator_handoff(handoff_path, training_root=training_root)

    payload["training_options"]["imgsz"] = "960"
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(OperatorHandoffError, match="must be integers"):
        load_operator_handoff(handoff_path, training_root=training_root)


def _upgrade_handoff_to_schema5(
    handoff_path: Path,
    *,
    position_training_mode: str,
    position_activation: str = "preserve",
) -> dict:
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 5
    payload["training_options"] = {
        "epochs": 20,
        "augmentations_per_image": 20,
        "batch": 8,
        "imgsz": 640,
        "position_training_mode": position_training_mode,
        "position_activation": position_activation,
    }
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _upgrade_handoff_to_schema6(
    handoff_path: Path,
    *,
    station_data_dir: Path,
    inference_project_root: Path,
) -> dict:
    payload = _upgrade_handoff_to_schema5(
        handoff_path,
        position_training_mode="yolo_only",
    )
    payload["schema_version"] = 6
    payload["inference_station_data_dir"] = str(station_data_dir.resolve())
    payload["inference_project_root"] = str(inference_project_root.resolve())
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _write_acceptance_snapshot(station_data_dir: Path) -> Path:
    acceptance_root = station_data_dir / "acceptance" / "Cable1" / "A"
    snapshot_root = acceptance_root / "snapshots" / "current"
    snapshot_root.mkdir(parents=True)
    manifest_path = snapshot_root / "ground_truth.csv"
    manifest_path.write_text(
        "sample_id,review_status,expected_verdict,machine_status\n"
        "sample,confirmed,OK,OK\n",
        encoding="utf-8",
    )
    (snapshot_root / "snapshot.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "snapshot_id": snapshot_root.name,
                "record_count": 1,
                "confirmed_count": 1,
                "manifest_sha256": hashlib.sha256(
                    manifest_path.read_bytes()
                ).hexdigest(),
                "metrics": {"confirmed": 1, "fp": 0, "fn": 0},
            }
        ),
        encoding="utf-8",
    )
    return acceptance_root


def _write_schema6_workspace(
    workspace_root: Path,
    *,
    training_data: str = "train/data",
) -> None:
    (workspace_root / "workspace.yaml").write_text(
        f"""\
schema_version: 1
projects:
  training: train
  inference: inference
paths:
  training_data: {training_data}
  inference_models: inference/models
  station_data: station_data
  inference_results: Result
  inference_artifacts: artifacts/inference
""",
        encoding="utf-8",
    )


def test_schema6_requires_explicit_workspace_paths(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = _upgrade_handoff_to_schema5(
        handoff_path,
        position_training_mode="yolo_only",
    )
    payload["schema_version"] = 6
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(OperatorHandoffError, match="inference_station_data_dir"):
        load_operator_handoff(handoff_path, training_root=training_root)

    station_data_dir = tmp_path / "station_data"
    station_data_dir.mkdir()
    payload["inference_station_data_dir"] = str(station_data_dir)
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(OperatorHandoffError, match="inference_project_root"):
        load_operator_handoff(handoff_path, training_root=training_root)


def test_schema6_uses_station_acceptance_and_explicit_deploy_roots(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    station_data_dir = tmp_path / "station_data"
    inference_project_root = tmp_path / "inference"
    station_data_dir.mkdir()
    inference_project_root.mkdir(exist_ok=True)
    _write_schema6_workspace(tmp_path)
    payload = _upgrade_handoff_to_schema6(
        handoff_path,
        station_data_dir=station_data_dir,
        inference_project_root=inference_project_root,
    )
    _write_station_position_state(
        Path(payload["inference_models_dir"]), enabled=False
    )
    acceptance_root = _write_acceptance_snapshot(station_data_dir)

    handoff = load_operator_handoff(handoff_path, training_root=training_root)
    prepared = apply_handoff_to_config({"yolo_training": {}}, handoff)
    deploy = prepared["yolo_training"]["deploy"]

    assert handoff.inference_station_data_dir == station_data_dir.resolve()
    assert handoff.inference_project_root == inference_project_root.resolve()
    assert deploy["inference_project_root"] == str(inference_project_root.resolve())
    assert deploy["color_revisions_root"] == str(
        station_data_dir.resolve() / ".color_revisions"
    )
    assert deploy["inspection_releases_root"] == str(
        station_data_dir.resolve() / ".inspection_releases"
    )
    assert deploy["acceptance_gate"]["enabled"] is True
    assert deploy["acceptance_gate"]["dataset_root"] == str(acceptance_root)
    snapshot_manifest = acceptance_root / "snapshots" / "current" / "ground_truth.csv"
    assert deploy["acceptance_gate"]["snapshot_manifest_sha256"] == hashlib.sha256(
        snapshot_manifest.read_bytes()
    ).hexdigest()


def test_schema6_missing_acceptance_fails_closed(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    station_data_dir = tmp_path / "station_data"
    inference_project_root = tmp_path / "inference"
    station_data_dir.mkdir()
    inference_project_root.mkdir(exist_ok=True)
    _write_schema6_workspace(tmp_path)
    payload = _upgrade_handoff_to_schema6(
        handoff_path,
        station_data_dir=station_data_dir,
        inference_project_root=inference_project_root,
    )
    _write_station_position_state(
        Path(payload["inference_models_dir"]), enabled=False
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(OperatorHandoffError, match="acceptance data is missing"):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


def test_schema6_rejects_paths_outside_workspace_contract(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    station_data_dir = tmp_path / "station_data"
    inference_project_root = tmp_path / "inference"
    rogue_station_data = tmp_path / "rogue-station-data"
    for path in (station_data_dir, rogue_station_data):
        path.mkdir()
    inference_project_root.mkdir(exist_ok=True)
    _write_schema6_workspace(tmp_path)
    _upgrade_handoff_to_schema6(
        handoff_path,
        station_data_dir=rogue_station_data,
        inference_project_root=inference_project_root,
    )

    with pytest.raises(OperatorHandoffError, match="does not match workspace.yaml"):
        load_operator_handoff(handoff_path, training_root=training_root)


def test_schema6_uses_workspace_training_data_for_latest_and_load(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    data_root = tmp_path / "shared" / "operator-training-data"
    handoff_path = _write_schema3_handoff(training_root, data_root=data_root)
    station_data_dir = tmp_path / "station_data"
    inference_project_root = tmp_path / "inference"
    station_data_dir.mkdir()
    inference_project_root.mkdir(exist_ok=True)
    _write_schema6_workspace(
        tmp_path,
        training_data="shared/operator-training-data",
    )
    _upgrade_handoff_to_schema6(
        handoff_path,
        station_data_dir=station_data_dir,
        inference_project_root=inference_project_root,
    )
    operator_root = data_root / ".operator_handoff"
    (operator_root / "latest.json").write_text(
        handoff_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    resolved = resolve_latest_operator_handoff(training_root)
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    assert resolved == handoff_path.resolve()
    assert handoff.data_root == data_root.resolve()


@pytest.mark.parametrize(
    ("canonical_condition", "expected_job"),
    [
        ("resumable", "canonical"),
        ("terminal", "legacy"),
        ("corrupt", "legacy"),
    ],
)
def test_schema6_latest_selection_prefers_resumable_job_across_roots(
    tmp_path: Path,
    canonical_condition: str,
    expected_job: str,
) -> None:
    training_root = tmp_path / "train"
    canonical_data_root = tmp_path / "shared" / "operator-training-data"
    canonical_handoff = _write_schema3_handoff(
        training_root,
        data_root=canonical_data_root,
    )
    station_data_dir = tmp_path / "station_data"
    inference_project_root = tmp_path / "inference"
    station_data_dir.mkdir()
    inference_project_root.mkdir(exist_ok=True)
    _write_schema6_workspace(
        tmp_path,
        training_data="shared/operator-training-data",
    )
    _upgrade_handoff_to_schema6(
        canonical_handoff,
        station_data_dir=station_data_dir,
        inference_project_root=inference_project_root,
    )

    legacy_handoff = _write_schema3_handoff(training_root)
    _upgrade_handoff_to_schema5(
        legacy_handoff,
        position_training_mode="yolo_only",
    )
    (legacy_handoff.parent.parent.parent / "latest.json").write_text(
        legacy_handoff.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (legacy_handoff.parent / "status.json").write_text(
        json.dumps({"state": "queued"}),
        encoding="utf-8",
    )

    canonical_latest = canonical_handoff.parent.parent.parent / "latest.json"
    if canonical_condition == "corrupt":
        canonical_latest.write_text("{", encoding="utf-8")
    else:
        canonical_latest.write_text(
            canonical_handoff.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        canonical_state = (
            "deployed" if canonical_condition == "terminal" else "queued"
        )
        (canonical_handoff.parent / "status.json").write_text(
            json.dumps({"state": canonical_state}),
            encoding="utf-8",
        )

    expected_path = (
        canonical_handoff if expected_job == "canonical" else legacy_handoff
    )

    assert resolve_latest_operator_handoff(training_root) == expected_path.resolve()


def test_schema5_keeps_legacy_training_data_root(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    shared_data = tmp_path / "shared" / "operator-training-data"
    shared_data.mkdir(parents=True)
    _write_schema6_workspace(
        tmp_path,
        training_data="shared/operator-training-data",
    )
    _upgrade_handoff_to_schema5(
        handoff_path,
        position_training_mode="yolo_only",
    )
    operator_root = training_root / "data" / ".operator_handoff"
    (operator_root / "latest.json").write_text(
        handoff_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    assert resolve_latest_operator_handoff(training_root) == handoff_path.resolve()
    assert load_operator_handoff(
        handoff_path,
        training_root=training_root,
    ).data_root == (training_root / "data").resolve()


def test_runtime_weight_resolves_models_prefix_against_custom_models_root(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    custom_models = tmp_path / "custom-model-store"
    handoff_path = _write_handoff(training_root, models_dir=custom_models)
    handoff = load_operator_handoff(handoff_path, training_root=training_root)
    runtime_weight = (
        custom_models
        / "Cable1"
        / "A"
        / "yolo"
        / "weights"
        / "custom.onnx"
    )
    runtime_weight.write_bytes(b"custom-runtime")
    config_path = custom_models / "Cable1" / "A" / "yolo" / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"weights": "models/Cable1/A/yolo/weights/custom.onnx"}
        ),
        encoding="utf-8",
    )

    assert find_deployed_runtime_weight(handoff) == runtime_weight.resolve()


def _write_station_position_state(
    models_dir: Path, *, enabled: bool
) -> None:
    config_path = models_dir / "Cable1" / "A" / "yolo" / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "position_config": {
                    "Cable1": {"A": {"enabled": enabled}}
                }
            }
        ),
        encoding="utf-8",
    )


def test_schema5_forced_position_mode_fails_before_training_without_ok_goldens(
    tmp_path,
):
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = _upgrade_handoff_to_schema5(
        handoff_path,
        position_training_mode="calibrate_validate",
    )
    _write_station_position_state(
        Path(payload["inference_models_dir"]), enabled=False
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(
        OperatorHandoffError,
        match=r"requires at least 10 eligible OK golden samples; found 0 OK",
    ):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


def test_legacy_active_position_station_fails_before_training_without_goldens(
    tmp_path,
):
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    _write_station_position_state(
        Path(payload["inference_models_dir"]), enabled=True
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(
        OperatorHandoffError,
        match=r"requires at least 10 eligible OK golden samples; found 0 OK",
    ):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


def test_schema5_yolo_only_rejects_an_active_position_station(tmp_path):
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = _upgrade_handoff_to_schema5(
        handoff_path,
        position_training_mode="yolo_only",
    )
    _write_station_position_state(
        Path(payload["inference_models_dir"]), enabled=True
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(OperatorHandoffError, match="explicitly disabled"):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


def test_schema5_position_goldens_are_reserved_for_test_and_enable_after_gate(
    tmp_path,
):
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    payload = _upgrade_handoff_to_schema5(
        handoff_path,
        position_training_mode="calibrate_validate",
        position_activation="enable_after_gate",
    )
    _write_station_position_state(
        Path(payload["inference_models_dir"]), enabled=False
    )
    manifest = (
        training_root
        / "data"
        / "Cable1"
        / "A"
        / "metadata"
        / "review_dataset_manifest.csv"
    )
    manifest.write_text(
        "sample_id,output_image,output_label,annotation_status,review_label\n"
        "ready1,,,verified_annotation,false_positive\n",
        encoding="utf-8",
    )
    with manifest.open("a", encoding="utf-8") as handle:
        for index in range(10):
            handle.write(
                f"position-ok-{index},,,verified_snapshot,position_false_reject\n"
            )
    payload["targets"][0]["total_ready_count"] = 11
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")

    handoff = load_operator_handoff(handoff_path, training_root=training_root)
    prepared = apply_handoff_to_config({"yolo_training": {}}, handoff)

    assert prepared["operator_feedback"]["position_golden_ok_count"] == 10
    assert prepared["train_test_split"]["force_train_sample_ids"] == ["ready1"]
    assert prepared["train_test_split"]["force_test_sample_ids"] == [
        f"position-ok-{index}" for index in range(10)
    ]
    position = prepared["yolo_training"]["position_validation"]
    deploy = prepared["yolo_training"]["deploy"]
    assert position["enabled"] is True
    assert position["gate"]["enabled"] is True
    assert deploy["position_contract_policy"] == "validate_candidate"
    assert deploy["position_activation"] == "enable"


def test_handoff_rejects_confirmation_only_feedback(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    manifest = (
        training_root
        / "data"
        / "Cable1"
        / "A"
        / "metadata"
        / "review_dataset_manifest.csv"
    )
    manifest.write_text(
        "sample_id,output_image,output_label,annotation_status,review_label\n"
        "ready1,,,verified_snapshot,confirmed_ng\n",
        encoding="utf-8",
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(OperatorHandoffError, match="operator_feedback_not_actionable"):
        apply_handoff_to_config({"yolo_training": {"class_names": ["Black"]}}, handoff)


@pytest.mark.parametrize("corrected_sample", ["ready1", "another-sample"])
def test_a_confirmed_case_with_corrected_boxes_starts_training(
    tmp_path: Path, corrected_sample: str
) -> None:
    """確認 NG with a missing box: a person added it, so the model can learn from it."""
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    manifest = (
        training_root / "data" / "Cable1" / "A" / "metadata"
        / "review_dataset_manifest.csv"
    )
    manifest.write_text(
        "sample_id,output_image,output_label,annotation_status,review_label\n"
        "ready1,,,verified_annotation,confirmed_ng\n",
        encoding="utf-8",
    )
    (handoff_path.parent / "label_corrections.jsonl").write_text(
        json.dumps({"sample_id": corrected_sample, "label_sha256": "ab"}) + "\n",
        encoding="utf-8",
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)
    config = {"yolo_training": {"class_names": ["Black"]}}

    if corrected_sample != "ready1":
        with pytest.raises(OperatorHandoffError, match="not_actionable"):
            apply_handoff_to_config(config, handoff)
        return
    feedback = apply_handoff_to_config(config, handoff)["operator_feedback"]
    assert (feedback["corrected_count"], feedback["confirmed_count"]) == (1, 0)
    assert feedback["actionable_count"] == 1


def test_legacy_position_feedback_waits_before_training_until_minimum_is_met(
    tmp_path: Path,
) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    manifest = (
        training_root
        / "data"
        / "Cable1"
        / "A"
        / "metadata"
        / "review_dataset_manifest.csv"
    )
    manifest.write_text(
        "sample_id,output_image,output_label,annotation_status,review_label\n"
        "ready1,,,verified_snapshot,position_false_reject\n",
        encoding="utf-8",
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(
        OperatorHandoffError,
        match=r"requires at least 10 eligible OK golden samples; found 1 OK",
    ):
        apply_handoff_to_config(
            {"yolo_training": {"class_names": ["Black"]}},
            handoff,
        )


def test_handoff_rejects_runtime_onnx_without_exact_paired_pt(tmp_path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_handoff(training_root)
    handoff = load_operator_handoff(handoff_path, training_root=training_root)
    station = handoff.inference_models_dir / "Cable1" / "A" / "yolo"
    runtime = station / "weights" / "best.onnx"
    runtime.write_bytes(b"runtime")
    (station / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "weights": "models/Cable1/A/yolo/weights/best.onnx",
                "position_config": {
                    "Cable1": {"A": {"enabled": False}}
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(OperatorHandoffError, match="deployed_training_pair_missing"):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


def test_handoff_accepts_checksum_verified_runtime_and_training_pair(
    tmp_path,
) -> None:
    import yaml

    training_root = tmp_path / "train"
    handoff_path = _write_handoff(training_root)
    handoff = load_operator_handoff(handoff_path, training_root=training_root)
    station = handoff.inference_models_dir / "Cable1" / "A" / "yolo"
    training_weight = station / "weights" / "best.pt"
    runtime = station / "weights" / "Cable1_A_v1.0.0_20260715.onnx"
    runtime.write_bytes(b"runtime")
    (station / "config.yaml").write_text(
        yaml.safe_dump(
            {
                "weights": (
                    f"models/Cable1/A/yolo/weights/{runtime.name}"
                ),
                "position_config": {
                    "Cable1": {"A": {"enabled": False}}
                },
            }
        ),
        encoding="utf-8",
    )
    (station / "deployment_manifest.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "deployed_file": runtime.name,
                "weight_sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
                "training_weight_file": training_weight.name,
                "training_weight_sha256": hashlib.sha256(
                    training_weight.read_bytes()
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    prepared = apply_handoff_to_config({"yolo_training": {}}, handoff)

    assert Path(prepared["yolo_training"]["model"]) == training_weight.resolve()


def test_schema3_snapshot_merges_only_matching_legacy_raw_pairs(tmp_path: Path) -> None:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    legacy_root = training_root / "data" / "Cable1" / "raw"
    legacy_images = legacy_root / "images"
    legacy_labels = legacy_root / "labels"
    legacy_images.mkdir(parents=True)
    legacy_labels.mkdir(parents=True)
    matching_stem = "old-yolo_Cable1_A_120000"
    other_area_stem = "old-yolo_Cable1_B_120001"
    (legacy_images / f"{matching_stem}.jpg").write_bytes(b"area-a")
    (legacy_labels / f"{matching_stem}.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    (legacy_images / f"{other_area_stem}.jpg").write_bytes(b"area-b")
    (legacy_labels / f"{other_area_stem}.txt").write_text(
        "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
    )
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    snapshot_handoff = materialize_job_dataset_snapshot(handoff)

    snapshot = snapshot_handoff.selected_target.dataset_root
    assert (snapshot / "raw" / "images" / f"{matching_stem}.jpg").is_file()
    assert not (snapshot / "raw" / "images" / f"{other_area_stem}.jpg").exists()
    snapshot_manifest = json.loads(
        (handoff_path.parent / "dataset_snapshot.json").read_text(encoding="utf-8")
    )
    assert snapshot_manifest["legacy_image_count"] == 1


# -- production rules (schema 7) ---------------------------------------------------


def _schema7_handoff(tmp_path: Path, station_rules: object) -> tuple[Path, Path]:
    training_root = tmp_path / "train"
    handoff_path = _write_schema3_handoff(training_root)
    station_data_dir = tmp_path / "station_data"
    inference_project_root = tmp_path / "inference"
    station_data_dir.mkdir()
    inference_project_root.mkdir(exist_ok=True)
    _write_schema6_workspace(tmp_path)
    payload = _upgrade_handoff_to_schema6(
        handoff_path,
        station_data_dir=station_data_dir,
        inference_project_root=inference_project_root,
    )
    payload["schema_version"] = 7
    payload["targets"][0]["station_rules"] = station_rules
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")
    return handoff_path, training_root


def test_schema7_handoff_loads_station_rules(tmp_path: Path) -> None:
    config = {"conf_thres": 0.33, "steps": {"cross_class_duplicate_filter": {"mode": "suppress"}}}
    rules = {"source": "release:inspection-v1.0.10/r1", "sha256": rules_sha256(config), "config": config}
    handoff_path, training_root = _schema7_handoff(tmp_path, rules)

    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    loaded = handoff.selected_target.station_rules
    assert loaded is not None
    assert dict(loaded.config) == config
    assert loaded.source == "release:inspection-v1.0.10/r1"
    assert loaded.sha256 == rules_sha256(config)


def test_station_rules_checksum_mismatch_is_rejected(tmp_path: Path) -> None:
    config = {"conf_thres": 0.33}
    rules = {"source": "live_config", "sha256": rules_sha256({"conf_thres": 0.9}), "config": config}
    handoff_path, training_root = _schema7_handoff(tmp_path, rules)

    with pytest.raises(OperatorHandoffError, match="station_rules"):
        load_operator_handoff(handoff_path, training_root=training_root)


def test_schema8_is_rejected(tmp_path: Path) -> None:
    config = {"conf_thres": 0.33}
    rules = {"source": "live_config", "sha256": rules_sha256(config), "config": config}
    handoff_path, training_root = _schema7_handoff(tmp_path, rules)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    payload["schema_version"] = 8
    handoff_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(OperatorHandoffError, match="Unsupported operator handoff schema"):
        load_operator_handoff(handoff_path, training_root=training_root)


def _write_live_station(models_dir: Path, config: dict) -> None:
    station = models_dir / "Cable1" / "A" / "yolo"
    station.mkdir(parents=True, exist_ok=True)
    (station / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def test_existing_station_without_rules_is_refused(tmp_path: Path) -> None:
    handoff_path, training_root = _schema7_handoff(tmp_path, None)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    _write_live_station(Path(payload["inference_models_dir"]), {"position_config": {"Cable1": {"A": {"enabled": False}}}})
    _write_acceptance_snapshot(tmp_path / "station_data")
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(OperatorHandoffError, match="station_rules_missing"):
        apply_handoff_to_config({"yolo_training": {}}, handoff)


def test_rules_are_passed_to_deploy_and_set_evaluation_conf(tmp_path: Path) -> None:
    config = {"conf_thres": 0.33, "position_config": {"Cable1": {"A": {"enabled": False}}}}
    rules = {"source": "live_config", "sha256": rules_sha256(config), "config": config}
    handoff_path, training_root = _schema7_handoff(tmp_path, rules)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    _write_live_station(Path(payload["inference_models_dir"]), config)
    _write_acceptance_snapshot(tmp_path / "station_data")
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    prepared = apply_handoff_to_config(
        {"yolo_training": {"export_detection_config": {"conf_thres": 0.25}}}, handoff
    )

    assert prepared["yolo_evaluation"]["conf"] == 0.33
    deploy = prepared["yolo_training"]["deploy"]
    assert deploy["operator_job"] is True
    assert deploy["station_rules"] == {"source": "live_config", "sha256": rules_sha256(config), "config": config}


def test_yolo_only_without_a_station_position_setting_says_so(tmp_path: Path) -> None:
    config = {"conf_thres": 0.4}
    rules = {"source": "live_config", "sha256": rules_sha256(config), "config": config}
    handoff_path, training_root = _schema7_handoff(tmp_path, rules)
    payload = json.loads(handoff_path.read_text(encoding="utf-8"))
    _write_live_station(Path(payload["inference_models_dir"]), config)
    _write_acceptance_snapshot(tmp_path / "station_data")
    handoff = load_operator_handoff(handoff_path, training_root=training_root)

    with pytest.raises(OperatorHandoffError, match="position_setting_missing"):
        apply_handoff_to_config({"yolo_training": {}}, handoff)
