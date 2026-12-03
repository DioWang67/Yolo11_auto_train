# Configuration Reference

This document summarises the keys expected in `configs/default_pipeline.yaml` (the
packaged `picture_tool/resources/default_pipeline.yaml` is used only when the config
file is missing), the default values, and typical usage patterns so new frontends or
automation can build valid configs without reading the entire YAML manually.

## Top-level structure

```
pipeline:                # Task orchestration and logging
format_conversion:       # Image format conversion settings
anomaly_detection:       # Classical statistical anomaly masks (not Anomalib)
anomalib_training:       # Anomalib training (anomalib_train task)
anomalib_package:        # Anomalib packaging for yolo11_inference (anomalib_package task)
image_augmentation:      # Generic image augmentation
yolo_augmentation:       # YOLO specific augmentation
train_test_split:        # Dataset splitter settings
yolo_training:           # Ultralytics YOLO training / export / deploy
yolo_evaluation:         # Evaluation settings and the evaluation gate (`gate`)
batch_inference:         # Bulk inference after training
report:                  # Training report output (generate_report)
dataset_readiness:       # Pre-training readiness checks (review manifest, minimum counts)
dataset_lint (optional)  # Dataset lint/preview helpers
aug_preview (optional)   # Augmentation preview output
color_inspection (opt.)  # Colour inspection workflow configuration
color_verification:      # Offline colour verification
tracking:                # Experiment tracking (MLflow by default)
```

Below sections outline the most frequently adjusted blocks. All paths are
interpreted relative to the project root unless stated otherwise.

---

## `pipeline`

| Key             | Type     | Description |
|-----------------|----------|-------------|
| `log_file`      | str      | Log file path used by CLI/GUI pipeline runs. |
| `tasks`         | list     | Canonical task definitions (`name`, `enabled`, `dependencies`). GUI uses this for checkboxes. |
| `task_groups`   | mapping  | Named task presets consumed by `get_tasks_from_groups` and GUI presets. |
| `force` (opt.)  | bool     | When true, `_should_skip` will always execute tasks even if outputs look fresh. |

---

## `format_conversion`

| Key               | Type        | Description |
|-------------------|-------------|-------------|
| `input_dir`       | str         | Source image directory for conversion. |
| `input_formats`   | list[str]   | Allowed input suffixes (e.g. `[".bmp"]`). |
| `output_dir`      | str         | Destination directory for converted images. |
| `output_format`   | str         | Target suffix (e.g. `.png`). |
| `quality` (opt.)  | int         | JPEG output quality when relevant. |

---

## `image_augmentation` / `yolo_augmentation`

| Key                 | Type                   | Description |
|---------------------|------------------------|-------------|
| `input.image_dir`   | str                    | Input image root. |
| `input.label_dir`   | str (YOLO only)        | Label directory (YOLO augmentation). |
| `output.image_dir`  | str                    | Output augmented image directory. |
| `output.label_dir`  | str (YOLO only)        | Output label directory. |
| `augmentation`      | mapping                | Augmentation definition: `num_images`, `num_operations`, and per-operation params (`blur.kernel`, `flip.probability`, etc.). |
| `processing.num_workers` | int              | Worker count. Keep `0` on Windows/GUI to avoid spawning issues. |

---

## `train_test_split`

| Key                           | Type        | Description |
|-------------------------------|-------------|-------------|
| `input.image_dir`             | str         | Source image directory. |
| `input.label_dir`             | str         | Source label directory. |
| `input_formats`               | list[str]   | Allowed suffixes. |
| `label_format`                | str         | Label suffix (e.g. `.txt`). |
| `output.output_dir`           | str         | Root directory for split dataset (`train/val/test`). |
| `split_ratios.train/val/test` | float       | Ratios that must sum to 1.0. |
| `stratified`                  | bool        | Whether to stratify by label. |

---

## `yolo_training`

| Key                        | Type        | Description |
|----------------------------|-------------|-------------|
| `dataset_dir`              | str         | Root directory containing `train/val/test`. |
| `class_names`              | list[str]   | List of class labels, required by trainer. |
| `model`                    | str         | Model path or Ultralytics weight name. |
| `epochs`                   | int         | Training epochs. |
| `imgsz`                    | int         | Image size. |
| `batch`                    | int         | Batch size. |
| `device`                   | str         | `cpu`, `0`, etc. |
| `project`                  | str         | Ultralytics run directory root (e.g. `./runs/detect`). |
| `name`                     | str         | Run name inside project. |
| `workers` (opt.)           | int         | DataLoader workers; default 0 on Windows via trainer helper. |
| `position_validation`      | mapping     | Optional position validation config (see below). |
| `export_detection_config`  | mapping     | Post-training export settings (thresholds, output dir, expected items). |
| `export_onnx`              | mapping     | Post-training ONNX export settings. |
| `export_runtime`           | mapping     | Optional replacement for `export_onnx` (`format`: onnx, openvino, engine, torchscript). |
| `artifact_bundle`          | mapping     | Controls bundling of outputs (weights, configs, results). |
| `deploy`                   | mapping     | Deploy task: `enabled`, `inference_models_dir`, `product`, `area`, `version`, plus `runtime_pair_verification` and `acceptance_gate`. See [ARCHITECTURE §7](ARCHITECTURE.md). |

### `position_validation`
Common keys: `enabled` (bool), `product` (str), `area` (str), `imgsz`, `sample_dir`,
`config_path` or inline `config`. When enabled, GUI/mixin validates required
fields before allowing runs.

For automatic generation, use `calibration_source: labels` with
`calibration_image_dir` and `calibration_label_dir`. `golden_ok_dir` and
`golden_ng_dir` are independent acceptance sets. The nested `gate` block controls
minimum sample counts, maximum OK false-reject rate, minimum NG recall, baseline
regression limits, and calibration/Golden-Set disjointness. Deployment defaults
to `position_activation: preserve`. Operator retraining can instead set
`golden_manifest_path` and `golden_manifest_image_dir`; only position-specific
review outcomes in that holdout are evaluated. See
[Position retraining deployment](POSITION_RETRAINING_DEPLOYMENT.md).

### `export_detection_config`
Important keys: `enabled`, `output_path`, `weights_name`, `conf_thres`, `iou_thres`,
`current_product`, `area`, `expected_items`, `include_all_products`.

### `export_onnx`
Important keys: `enabled`, `weights_name` (defaults to `best.pt`), `imgsz`
(defaults to training `imgsz`), `device`, `half`, `dynamic`, `simplify`, `opset`.
When enabled, writes an `.onnx` next to the trained weights (e.g.
`runs/detect/train/weights/best.onnx`).

### `artifact_bundle`
Controls the optional `bundle/` directory created after training. Keys include
`enabled`, `dir_name`, `base_dir`, and toggles such as `include_weights`,
`include_detection_config`, `include_onnx`, etc.

---

## `batch_inference`

| Key            | Type   | Description |
|----------------|--------|-------------|
| `input_dir`    | str    | Images to run inference on. |
| `output_dir`   | str    | Destination for predicted CSV/visualisations. |
| `weights`      | str    | Path to YOLO weights. Defaults to latest run if unset. |
| `imgsz`        | int    | Inference image size. |
| `device`       | str    | Device string. |
| `conf`, `iou`  | float  | Prediction thresholds. |

---

## 顏色檢測 (`color_inspection`)

This block controls the LED/顏色檢測 workflow. Important keys:

- `colors`, `color_aliases`: Define colour mapping and alternative names.
- `color_conf_min_per_color`: Per-colour minimum confidence thresholds.
- `color_hue_range_margin`: Margin applied when matching hues.
- `build` / `detect` / `detect_dir` / `analyze`: Sub-configurations controlling
  template building, single-image detection, directory detection, and analysis.
- Paths inside each block follow the same relative-path convention as other sections.

---

## Data Sync (`data_sync` task)

The `data_sync` task runs `dvc pull` when both the `dvc` command and a `.dvc/`
repository are present, and skips otherwise. It reads no config block.

---

## Console entry points

Once installed (`pip install -e .`), the following interfaces are
available:

| Command | Description |
|---------|-------------|
| `picture-tool-pipeline run --config CONFIG --tasks TASK1 --tasks TASK2` | Run the pipeline from the CLI. |
| `python -m picture_tool.main_pipeline run --config CONFIG ...` | Module form of the same CLI. |
| `picture-tool-gui` or `python -m picture_tool.gui.app` | Launch the Qt GUI. |

### CLI Overrides and Product Shortcut
The CLI supports overriding specific configuration values dynamically:
- `--device`, `--epochs`, `--imgsz`, `--batch`: Overrides fields under `yolo_training`.
- `--weights`, `--model`, `--project`, `--name`: Overrides paths for models and run names.
- `--infer-input`, `--infer-output`: Overrides inference targets.

**The `--product` Flag (Extremely Useful)**
The `--product <name>` argument (or `--product <name>,<area>`) is a powerful override shortcut that configures the entire pipeline for a specific product without rewriting the YAML. It implicitly performs the following rebindings (`path_resolver.py`; `[/<area>]` only when an area is given):
1. `yolo_augmentation.input.image_dir` -> `data/<product>[/<area>]/raw/images`
2. `yolo_augmentation.input.label_dir` -> `data/<product>[/<area>]/raw/labels`
3. `yolo_training.project` -> `runs/<product>[/<area>]`, `yolo_training.name` -> `train`
4. `yolo_training.position_validation.product` -> `<product>`

---

## Tips

- Keep `yolo_training.workers` at `0` on Windows/GUI to avoid multiprocessing
  crashes.
- Use `pipeline.task_groups` to define higher-level presets for GUI/CLI reuse.
- After editing your config file, the GUI can reload via the **Reload** button; CLI will re-read before each task execution via `load_config_if_updated`.
