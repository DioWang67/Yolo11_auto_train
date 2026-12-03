# Quick Start Guide

## Installation

```bash
# Clone repository
git clone <repo-url>
cd Yolo11_auto_train

# Install dependencies (locked set)
pip install -r requirements/requirements.txt

# Optional: Install GUI support
pip install -e ".[gui]"
```

## Basic Usage

### 1. Prepare Configuration

Create or edit `configs/my_project.yaml`:

```yaml
pipeline:
  # `run` without --tasks/--task-groups executes every entry here whose
  # `enabled` is not false (dependencies come from the code, not this list).
  tasks:
    - name: dataset_splitter
    - name: yolo_train
    - name: yolo_evaluation

train_test_split:
  input:
    image_dir: "./data/raw/images"
    label_dir: "./data/raw/labels"
  output:
    output_dir: "./data/split"
  split_ratios:
    train: 0.7
    val: 0.2
    test: 0.1

yolo_training:
  model: "./models/yolo11n.pt"
  class_names: ["red", "green", "blue"]
  epochs: 50
  imgsz: 640
  batch: 16
  device: "0"  # GPU index, or "cpu"
```

### 2. Run Pipeline

#### CLI
```bash
python -m picture_tool.main_pipeline run --config configs/my_project.yaml
```

#### GUI
```bash
python -m picture_tool.gui.app
```

### 3. Check Results

Training outputs (versioned — each run creates a new directory):
```
runs/detect/
  ├── train/          ← first run
  │   ├── weights/
  │   │   ├── best.pt
  │   │   └── last.pt
  │   ├── results.csv
  │   └── confusion_matrix.png
  ├── train2/         ← second run (--force)
  └── train3/         ← third run (--force)
```

> **Skip behaviour**: if the dataset and config are unchanged from the last run, `yolo_train` is skipped automatically. Use `--force` to bypass and create a new versioned run directory.

## Common Tasks

### Train a Model
```bash
python -m picture_tool.main_pipeline run --config configs/default_pipeline.yaml --tasks yolo_train
```

To force retrain even when data/config is unchanged (creates `train2`, `train3`, …):
```bash
python -m picture_tool.main_pipeline run --config configs/default_pipeline.yaml --tasks yolo_train --force
```

### Run Inference
```bash
python -m picture_tool.main_pipeline run --config configs/default_pipeline.yaml \
  --tasks batch_inference --weights <run>/weights/best.pt --infer-input <image dir>
```

### Export to ONNX
Enable in config:
```yaml
yolo_training:
  export_onnx:
    enabled: true
    simplify: true
```

## Next Steps

- See [Architecture](../ARCHITECTURE.md)
- See [Config Reference](../config_reference.md)
- See [Inference, Retraining and Deployment Loop](../SEAMLESS_WORKFLOW.md) and Architecture §7 for deployment
