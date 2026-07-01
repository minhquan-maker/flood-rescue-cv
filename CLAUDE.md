# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Flood rescue drone computer vision system. YOLOv11-based detection of citizens and vehicles in aerial drone footage. The active project is the entire `03_drone-cv/` repo (2-class). The original upstream source is preserved read-only at `reference/urban-disaster-monitor/` (Urban Disaster Monitor by Carolina Soares, 6-class).

- Active model: **2-class** (`citizen`, `vehicle`). The `rescuer` class is declared in code (`AG_CLASSES`) and `CLASS_REMAP`, but is **not trained** until a dedicated dataset is found.
- Weights in `app/weights/` ship as base (pre-trained) YOLOv11 fallbacks. Fine-tuned weights go to `experiments/<variant>/best.pt` after `training/pipeline.py` runs and are auto-copied to `app/weights/<variant>.pt`.

## Running the App

Python venv lives at the project root: `./venv/`.

```bash
# AquaGuard app (active)
./venv/bin/python app/app.py

# Original Urban Disaster Monitor (reference only, requires HF download)
./venv/bin/python reference/urban-disaster-monitor/app/app.py
```

Both open at `http://localhost:7860`. **Do not run both at once** — they share the venv and the port.

```bash
# Lint (install ruff into the venv if not present: ./venv/bin/pip install ruff)
./venv/bin/ruff check .
```

## Training

**Manual training** (assumes `dataset/` is already populated — run from project root):
```bash
./venv/bin/python training/train.py --model yolov11m --epochs 100
```

**Full pipeline** (download VisDrone + FloodNet → convert → merge 80/10/10 → train → copy best weights into `app/weights/`):
```bash
./venv/bin/python training/pipeline.py --epochs 100 --imgsz 1280
```

Stage flags: `--download-only`, `--convert-only`, `--train-only`. Live training outputs go to `runs/detect/<name>/` (created at runtime by Ultralytics). After training, `training/pipeline.py` copies `best.pt` into `app/weights/<variant>.pt` and the full Ultralytics run (plots, csv, args, validation batches) lives in `experiments/<variant>/`.

CPU fallback: `batch=4` if no GPU detected. FloodNet requires the `kaggle` CLI (`pip install kaggle` + API token in `~/.kaggle/kaggle.json`); VisDrone downloads via `curl`.

**Colab:** `training/colab_train.ipynb` runs the pipeline on a free T4 GPU.

## Architecture

**Detection pipeline** — `app/app.py` (~570 lines):

1. `get_model_path()` — looks up weights in `app/weights/<variant>.pt` first, then falls back to `experiments/<variant>/best.pt`. Raises `FileNotFoundError` if neither exists.
2. `costum_bounding_box()` (misspelled in code — do NOT fix without checking) — draws labeled boxes via OpenCV with hardcoded BGR colors keyed by class index 0–5. The color table supports 6 classes even though only 2 are trained.
3. `CLASS_REMAP` — dict that maps source class names (`civilian`/`civilians`/`cat`/`cow`/etc.) to AquaGuard names (`citizen`/`rescuer`/`vehicle`) at display time.
4. `build_summary_html()` — generates the detection summary panel as raw HTML for the Gradio `gr.HTML` output. Uses Gradio CSS variables (`var(--color_accent)`, `var(--border_color_primary)` etc.) so it responds correctly to light/dark/system mode.
5. Two Gradio tabs — Image and Video (no emoji labels; all icons are inline SVG via Gradio `gr.HTML`). Video tab runs frame-by-frame with `frame_skip=3`; skips detection on non-key frames but still writes the last annotated frame. Output video is a temp `.mp4` written with `mp4v` codec.

**Theme system** — `app/app.py` + `app/custom.css`:

- The Gradio theme is built with `Default()` + a custom `colors.Color` for the primary hue (electric cyan `#0096c7`) + `GoogleFont` for Plus Jakarta Sans and Syne. Dark mode is handled natively by Gradio 5.35.0's `.dark` class on `.gradio-container`.
- `app/custom.css` (~670 lines) styles only the custom `.ag-*` HTML fragments (header, footer, results cards, about page, upload zone, spinner). **Only use `.ag-*` prefixed selectors** — generic selectors like `.row`, `.col`, `[class*="row"]` will break Gradio's internal flex layout.
- The Gradio theme parameter has moved to `launch()` in Gradio 5.35.0 (passing it to `gr.Blocks()` emits a deprecation warning; the code still works but prefer moving it to `launch()`).

**Dataset pipeline** — `training/pipeline.py` (~600 lines) downloads VisDrone (aerial drone, GitHub release) and FloodNet (Kaggle `kushalbhattarai/floodnet`), converts both to YOLO format with class remapping, merges into `dataset/{train,valid,test}/`, regenerates `dataset/data.yaml`, then trains.

**Class mappings** (see `training/pipeline.py`):
- VisDrone: pedestrian/people/bicycle → citizen (0); car/van/bus/truck/tricycle/awning-tricycle → vehicle (1); `others` class skipped; ignored regions (`score == 0`) skipped.
- FloodNet: name-based mapping (`person`/`pedestrian`/`drowning` → citizen; `car`/`boat`/`vehicle` → vehicle) with positional fallback (cls_id 0 → citizen, 1 → vehicle) when `data.yaml` is absent.

## Detection Classes

| Old (source) | New (AquaGuard) | Description |
|-------------|-----------------|-------------|
| civilians / civilian | citizen | People needing rescue |
| rescuers / rescuer | rescuer | Rescue team members — **deferred, not in current training data** |
| cat, cow, dog, horse | vehicle | Boats, trucks, vehicles |

`data.yaml` trains 2 classes (`nc: 2`); `AG_CLASSES` in `app.py` lists 3 to keep `rescuer` displayed if a 3-class model is loaded later.

## Model Weights

Base weights shipped in `app/weights/`: `yolov11n.pt` (5.2MB), `yolov11s.pt` (18MB), `yolov11m.pt` (39MB), `yolov11l.pt` (49MB). Fine-tuned results from earlier runs: `experiments/yolov11{variant}/` (each contains `best.pt`, `args.yaml`, `results.csv`, plots, confusion matrices). Reported mAP@0.5 from those runs: nano 85.3%, small 86.9%, medium 86.2%, large 86.1%.

## Directory Layout

```
.
├── app/                  ← Gradio web app
│   ├── app.py            ← ~570 lines; theme built via Default() + GoogleFont
│   ├── custom.css        ← ~670 lines; only .ag-* selectors for custom HTML fragments
│   ├── requirements.txt  ← pinned dependencies (gradio 5.35.0, ultralytics, torch, opencv...)
│   └── weights/          ← runtime model weights (yolov11{n,s,m,l}.pt)
├── training/             ← training entry points
│   ├── pipeline.py       ← full download → convert → merge → train
│   ├── train.py          ← manual training (run from project root)
│   └── colab_train.ipynb ← Colab GPU path
├── dataset/              ← YOLO training data
│   ├── data.yaml
│   ├── raw/              ← re-created by pipeline.py (large, not persisted)
│   ├── visdrone_converted/
│   ├── floodnet_converted/
│   └── {train,valid,test}/{images,labels}/
├── experiments/          ← training outputs (best.pt + plots + csv)
│   └── yolov11{n,s,m,l}/
├── runs/                 ← Ultralytics live-training output (auto-created by Ultralytics)
├── notebooks/            ← tutorial/analysis notebooks
├── examples/             ← 40 sample images (inherited from upstream)
├── venv/                 ← shared Python environment (gradio, ultralytics, opencv, torch)
└── reference/            ← upstream source, read-only archive
    └── urban-disaster-monitor/
```

## Notebooks

- `training/colab_train.ipynb` — Colab training with GPU (primary production path)
- `notebooks/tutorial.ipynb` — end-to-end walkthrough
- `notebooks/training-yolo-dataset.ipynb` — training walkthrough
- `notebooks/metrics-and-comparison-yolo-models.ipynb` — variant comparison
- `notebooks/coco-vs-yolo-comparison.ipynb` — custom vs COCO pre-trained
- `notebooks/simulation-video-yolo.ipynb` — video detection simulation
- `notebooks/generative-images-synthetic-gemini.ipynb` — synthetic image generation with Gemini
