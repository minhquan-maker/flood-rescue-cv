# 2 — Pipeline: Data Processing & Training Flow

> How raw datasets become a working detection model.

---

## Overview

The pipeline (`training/pipeline.py`, ~600 lines) automates the full workflow:

```
Download → Extract → Convert → Merge → Train → Copy Weights
```

Run modes:
```bash
# Full pipeline
./venv/bin/python training/pipeline.py --epochs 100 --imgsz 1280

# Individual stages
./venv/bin/python training/pipeline.py --download-only
./venv/bin/python training/pipeline.py --convert-only
./venv/bin/python training/pipeline.py --train-only
```

## Stage 1: Download

Two datasets are downloaded to `dataset/raw/`:

| Dataset | Source | Method |
|---------|--------|--------|
| VisDrone 2019 | GitHub releases | `curl` (train + val zips) |
| FloodNet | Kaggle | `kaggle datasets download` (requires `kaggle` CLI) |

Files downloaded:
- `VisDrone2019-DET-train.zip` (~1.2 GB)
- `VisDrone2019-DET-val.zip` (~100 MB)
- `floodnet.zip` (via Kaggle)

## Stage 2: Convert

Each dataset is converted from its native annotation format to **YOLO format** (`class_id x_center y_center width height` — normalized 0–1).

### VisDrone Conversion

VisDrone uses a custom CSV-like format: `bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion`

Conversion rules:
- **score == 0** → skip (ignored region)
- Category mapping (see `VISDRONE_MAP` in `pipeline.py`):
  - `pedestrian` (0), `people` (1), `bicycle` (2) → **citizen** (0)
  - `car` (3), `van` (4), `bus` (5), `truck` (6), `tricycle` (7), `awning-tricycle` (8) → **vehicle** (1)
  - `others` (9) → skipped
- Bbox converted from absolute pixels to YOLO normalized format
- Output: `visdrone_<original_name>.jpg` + `.txt`

### FloodNet Conversion

FloodNet is already in YOLO format but uses different class names. Conversion is **name-based**:

- `person`, `people`, `pedestrian`, `human`, `drowning`, `flood_victim` → **citizen** (0)
- `car`, `truck`, `bus`, `van`, `vehicle`, `boat`, `motorcycle`, `bicycle`, `auto_rickshaw` → **vehicle** (1)
- Fallback: if no class name found, `cls_id 0` → citizen, `cls_id 1` → vehicle
- Unmapped classes → skipped
- Output: `floodnet_<index>_<original_name>.jpg` + `.txt`

## Stage 3: Merge

Converted datasets are merged with an **80/10/10** train/validation/test split:

```
random.seed(42)  # reproducible
shuffle → split 80% train / 10% valid / 10% test
```

Output structure:
```
dataset/
  data.yaml          # nc: 2, names: ['citizen', 'vehicle']
  train/
    images/          # ~80% of all images
    labels/
  valid/
    images/          # ~10%
    labels/
  test/
    images/          # ~10%
    labels/
```

## Stage 4: Train

Uses Ultralytics `YOLO.train()`:
- Base model: `yolo11n.pt` (auto-downloaded on first run)
- Default: 50 epochs, 640×640, batch 16
- Optimizer: auto (SGD)
- Augmentation: mosaic, flip, HSV, erasing (standard YOLO augmentations)
- AMP (mixed precision) enabled

See [4-training.md](4-training.md) for full hyperparameters.

## Stage 5: Post-Training

After training completes, `best.pt` is automatically copied to `app/weights/<variant>.pt` so the Gradio app can load it immediately.

## Directory Flow

```
dataset/raw/                    ← download stage (gitignored)
  ├── VisDrone2019-DET-*/
  └── floodnet.zip

dataset/visdrone_converted/     ← convert stage (gitignored)
dataset/floodnet_converted/     ← convert stage (gitignored)

dataset/                        ← merge stage
  ├── data.yaml
  ├── train/{images,labels}/
  ├── valid/{images,labels}/
  └── test/{images,labels}/

experiments/yolov11n/           ← train output (gitignored)
  ├── best.pt
  ├── results.csv
  ├── args.yaml
  └── *.png (plots)

app/weights/yolov11n.pt         ← auto-copied from experiments
```
