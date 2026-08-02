# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Flood rescue drone computer vision system. YOLOv11-based detection of citizens and vehicles in aerial drone footage. The active project is the entire repo (2-class). The original upstream source is preserved read-only at `docs/evidence/reference/urban-disaster-monitor/` (Urban Disaster Monitor by Carolina Soares, 6-class).

- Active model: **2-class** (`citizen`, `vehicle`). The `rescuer` class is declared in code (`AG_CLASSES`) and `CLASS_REMAP`, but is **not trained** until a dedicated dataset is found.
- Weights in `app/weights/` ship as base (pre-trained) YOLOv11 fallbacks. Fine-tuned weights go to `experiments/<variant>/best.pt` after `training/pipeline.py` runs and are auto-copied to `app/weights/<variant>.pt`.
- Full documentation lives in `docs/` (8 numbered files covering overview, pipeline, model, training, dataset, evaluation, deployment, troubleshooting).

## Running the App

Python venv lives at the project root: `./venv/`.

```bash
# AquaGuard app (active) — opens http://localhost:7860
./venv/bin/python app/app.py
```

```bash
# Lint (ruff must be installed first: pip install ruff)
./venv/bin/ruff check .
```

## Architecture

**Gradio web app** — `app/app.py` (~734 lines):

- `get_model_path()` — looks up weights in `app/weights/<variant>.pt`, then `experiments/<variant>/best.pt`. If neither exists, auto-downloads base weights from Ultralytics GitHub releases on startup.
- `costum_bounding_box()` (misspelled in code — do NOT fix without checking) — draws labeled boxes via OpenCV with hardcoded BGR colors keyed by class index 0–5.
- `CLASS_REMAP` — dict that maps source class names (`civilian`/`civilians`/`cat`/etc.) to AquaGuard names (`citizen`/`rescuer`/`vehicle`) at display time.
- `build_summary_html()` — generates the detection summary panel as raw HTML for `gr.HTML()`. Uses Gradio CSS variables (`var(--color_accent)`, etc.) so it responds to light/dark/system mode.
- Two Gradio tabs — Image and Video. Video tab runs frame-by-frame with `frame_skip=3`; skips detection on non-key frames but writes the last annotated frame. Output video is a temp `.mp4` written with `mp4v` codec.

**Theme system** — `app/app.py` + `app/custom.css` (~1480 lines):

- Theme built with `Default()` + custom `colors.Color` for electric cyan `#0096c7` + `GoogleFont` for Plus Jakarta Sans and IBM Plex Mono.
- Dark/system mode: CSS variable overrides set via `theme.set(body_background_fill_dark=...)` AND comprehensive `.gradio-container.dark` CSS block in `custom.css` for `.ag-*` custom elements.
- **Gradio version compatibility:** local venv = Gradio 5.35.0; HF Spaces runs 6.19.0. CSS loaded at module load (`CUSTOM_CSS = open("custom.css").read()`) and passed to `app.launch(theme=theme, css=CUSTOM_CSS)`. Never use `css_paths=` (removed in 5.x) or put `theme=` in `gr.Blocks()` (deprecated in 6.x).

**Training pipeline** — `training/pipeline.py` (~600 lines):

Downloads VisDrone + FloodNet → converts to YOLO format → merges 80/10/10 split → trains → copies `best.pt` to `app/weights/<variant>.pt`. Run:

```bash
./venv/bin/python training/pipeline.py --epochs 100 --imgsz 1280
```

Stage flags: `--download-only`, `--convert-only`, `--train-only`. Colab path: `training/colab_train.ipynb`.

**Active Colab training** — `training/colab_train.ipynb` (primary production path):

GPU training on Google Colab (T4 GPU). Uses the Ultralytics CLI via `!yolo detect=train ...` (the newer Ultralytics package uses `yolo` as the CLI entry point, not `ultralytics`). Current run:
- Dataset: **VisDrone2019 only** (`VisDrone2019-DET-train.zip` + `VisDrone2019-DET-val.zip`)
- Model: YOLOv11n (nano), 100 epochs, 640×640 input
- Validation: 548 images, 38,759 instances
- Downloaded weights saved as `yolo26n.pt` in Colab filesystem (same as `yolov11n.pt` — new Ultralytics CLI naming)
- Best checkpoint: `runs/detect/train/weights/best.pt`
- After training: download `best.pt` → copy to `app/weights/yolov11n.pt`

**Class mappings** (see `training/pipeline.py`):
- VisDrone: pedestrian/people/bicycle → citizen (0); car/van/bus/truck/tricycle → vehicle (1); ignored regions (`score == 0`) skipped.
- FloodNet: `person`/`pedestrian`/`drowning` → citizen; `car`/`boat`/vehicle → vehicle.

## Deployment

### Hugging Face Spaces (active — primary demo)

Live at: **https://minhquan2512.huggingface.co/spaces/aquaguard-drone-cv**

The Space repo lives in `aquaguard-drone-cv/` (cloned from HF). Deploy:

```bash
# After editing app/ locally, sync to HF Spaces copy
cp app/app.py aquaguard-drone-cv/
cp app/custom.css aquaguard-drone-cv/
cp app/requirements.txt aquaguard-drone-cv/
cd aquaguard-drone-cv && git add . && git commit && git push
```

**Binary weights cannot be committed to HF Spaces** — they are auto-downloaded by `get_model_path()` on cold start from Ultralytics releases. The `.gitignore` excludes `*.pt` files.

**Gradio 6.19.0 on HF Spaces** vs **Gradio 5.35.0 local**: the `theme` parameter must go in `launch()`, not `Blocks()`. Keep both copies in sync.

## Detection Classes

| Source name | AquaGuard name | Status |
|------------|----------------|--------|
| civilians / civilian | citizen | trained |
| rescuers / rescuer | rescuer | **not trained** — deferred |
| cat, cow, dog, horse | vehicle | trained |

`data.yaml` trains 2 classes (`nc: 2`); `AG_CLASSES` in `app.py` lists 3 to support a future 3-class model.

## Model Weights

Base weights in `app/weights/`: `yolov11n.pt` (5.2MB), `yolov11s.pt` (18MB), `yolov11m.pt` (39MB), `yolov11l.pt` (49MB). Fine-tuned results from merged VisDrone+FloodNet (50 epochs, 640px): `experiments/yolov11{variant}/` (best mAP@0.5: nano 85.3%, small 86.9%, medium 86.2%, large 86.1%). VisDrone-only results via Colab are in `training/colab_train.ipynb`.

## Directory Layout

```
app/                    Gradio web app
  app.py                UI + detection pipeline (~734 lines)
  custom.css            Dark/system overrides (~1480 lines); only .ag-* selectors
  requirements.txt      Pinned deps
  weights/              Base YOLOv11 weights (not committed to HF)
docs/                   Documentation (numbered 1–8)
  1-explain.md          Project overview (non-technical)
  2-pipeline.md         Training pipeline flow
  3-model.md            YOLOv11 architecture & variants
  4-training.md         Hyperparameters & experiments
  5-dataset.md          Dataset sources & class mapping
  6-evaluation.md       Results & metrics analysis
  7-deployment.md       HF Spaces deployment guide
  8-troubleshooting.md  Known issues & improvement roadmap
  evidence/
    reference/          Read-only upstream archive (urban-disaster-monitor)
  readme-demo.jpg       Demo screenshot for README
training/
  pipeline.py           Full download → convert → merge → train
  train.py              Manual training
  colab_train.ipynb     Colab GPU training
dataset/                YOLO training data (re-created by pipeline.py)
  data.yaml
  {train,valid,test}/
experiments/            Training run outputs (best.pt, plots, results.csv)
  yolov11{n,s,m,l}/
notebooks/              Tutorial + analysis notebooks (English only)
venv/                   Shared Python environment
```

## Notebooks

- `training/colab_train.ipynb` — Colab GPU path (**primary production training**). Uses `!yolo detect=train ...` via the Ultralytics CLI (package imported as `yolo`, not `ultralytics`). Trains YOLOv11n on VisDrone2019 at 640px for 100 epochs on a T4 GPU.
- `notebooks/tutorial.ipynb` — end-to-end walkthrough
- `notebooks/training-yolo-dataset.ipynb` — training walkthrough
- `notebooks/metrics-and-comparison-yolo-models.ipynb` — variant comparison
- `notebooks/coco-vs-yolo-comparison.ipynb` — custom vs COCO pre-trained
- `notebooks/simulation-video-yolo.ipynb` — video detection simulation
- `notebooks/generative-images-synthetic-gemini.ipynb` — synthetic image generation
