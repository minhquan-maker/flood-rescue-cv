# AquaGuard Drone CV

> **Real-time aerial object detection for flood rescue operations.** YOLOv11-powered computer vision that identifies citizens and vehicles in drone footage — giving rescue teams situational awareness when every second counts.

<p align="center">
  <a href="https://minhquan2512.huggingface.co/spaces/aquaguard-drone-cv"><img src="https://img.shields.io/badge/🤗-Live%20Demo-FFD21E?style=for-the-badge" alt="Live Demo"/></a>
  <a href="docs/1-explain.md"><img src="https://img.shields.io/badge/📚-Documentation-blue?style=for-the-badge" alt="Documentation"/></a>
  <a href="https://github.com/MinhQuan2512"><img src="https://img.shields.io/badge/👤-Author-181717?style=for-the-badge&logo=github" alt="Author"/></a>
</p>

<p align="center">
  <img src="docs/readme-demo.jpg" alt="AquaGuard Drone CV — Detection Demo" width="800"/>
</p>

<p align="center"><em>Aerial photo from Tulare County Sheriff's Office — 3 citizens detected with confidence 0.64–0.81</em></p>

---

## ⚡ What It Does

```
Drone footage  →  [ AquaGuard CV Engine ]  →  Bounding boxes + count summary
                     YOLOv11 × Gradio UI       citizen / rescuer / vehicle
```

| Input | Output |
|-------|--------|
| Aerial photo (JPG, PNG) | Annotated image + detection summary |
| Drone video (MP4, MOV, AVI) | Frame-by-frame annotated video + summary |

**Two-class production model** (citizen, vehicle) — `rescuer` slot reserved for future training.

---

## 🎯 Detection Classes

| | Class | Description | Status |
|---|-------|-------------|--------|
| 🟡 | **Citizen** | People stranded in floodwater, on rooftops, or in danger zones | ✅ Trained |
| 🔴 | **Rescuer** | Rescue team members for coordination | ⏳ Deferred — no dedicated dataset yet |
| 🟢 | **Vehicle** | Boats, trucks, cars, and rescue vehicles | ✅ Trained |

---

## ✨ Features

| 🖼️ Image Detection | 🎬 Video Detection | 📊 Live Summary | 🎚️ Model Selection |
|:---:|:---:|:---:|:---:|
| Upload any aerial photo | Full MP4/MOV/AVI processing | Count + confidence per class | YOLOv11n / s / m / l |
| Adjustable confidence | Frame skip for speed | Per-class color coding | Switch on the fly |
| Box + label overlay | Annotated output video | Real-time metrics | Auto-downloads weights |

---

## 🚀 Quick Start

```bash
# App auto-downloads base weights on first run (~5–50 MB depending on variant)
./venv/bin/python app/app.py
```

Then open **http://localhost:7860** in your browser.

The app is a single-file Gradio interface — no API keys, no GPU required for inference.

### Why each YOLOv11 size?

| Variant | Size | Speed | mAP@0.5 | Best For |
|---------|------|-------|---------|----------|
| **YOLOv11n** | 5.2 MB | ⚡ Fastest | 85.3% | Edge devices, real-time drone feeds |
| **YOLOv11s** | 18.2 MB | ⚡ Fast | **86.9%** ⭐ | **General use — best accuracy** |
| **YOLOv11m** | 38.6 MB | 🐢 Medium | 86.2% | Server-side, balanced |
| **YOLOv11l** | 48.8 MB | 🐢 Slower | 86.1% | When precision is non-negotiable |

> Results from merged VisDrone + FloodNet (50 epochs, 640×640). Full breakdown in [docs/6-evaluation.md](docs/6-evaluation.md).

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AquaGuard Drone CV                        │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│   ┌─────────┐     ┌──────────────┐     ┌──────────────┐    │
│   │  Input  │────▶│  YOLOv11     │────▶│  Annotated   │    │
│   │ Image/Vid│     │  Inference   │     │  Output      │    │
│   └─────────┘     └���─────┬───────┘     └─────────────��┘    │
│                           │                                  │
│                           ▼                                  │
│                    ┌──────────────┐                          │
│                    │  Detection   │  BGR-colored boxes       │
│                    │  Summary     │  Class labels + conf     │
│                    └─────────���────┘                          │
│                                                              │
├────────────────────────────────────────────────────��────────┤
│ Gradio 5.35 (local) / 6.19 (HF) │ Python 3.13 │ OpenCV 4.11 │
└───────────��─────────────────────────────────────────────────┘
```

**Single-file app** (`app/app.py` — ~734 lines):
- `get_model_path()` — auto-downloads weights from Ultralytics if not found locally
- `costum_bounding_box()` — OpenCV-based box drawer with per-class BGR colors (intentional typo, do not fix)
- `CLASS_REMAP` — maps upstream class names (`civilian`, `cat`, etc.) to AquaGuard labels at display time
- `build_summary_html()` — generates the live count panel using Gradio CSS variables
- Two tabs: **Image** and **Video** — Video uses `frame_skip=3` for speed

---

## 📊 Performance

**Training convergence (yolov11n, 50 epochs, 640px, merged dataset):**

| Epoch | mAP@0.5 | Precision | Recall |
|-------|---------|-----------|--------|
| 1 | 46.9% | 49.6% | 50.6% |
| 10 | 68.4% | 77.2% | 64.7% |
| 25 | 81.0% | 84.3% | 74.3% |
| **50** | **85.3%** | **85.2%** | **77.3%** |

**What works:**
- ✅ People detection in open areas (85–87% mAP)
- ✅ Consistent across model sizes (within 2%)
- ✅ Reasonable confidence scores (0.6–0.9 typical)

**Known limitations:**
- ⚠️ Vehicles from directly above (top-down angle) — under-represented in training data
- ⚠️ Partial occlusion — objects behind other objects
- ⚠️ Small/distant objects at 640px — limited pixel coverage
- ⚠️ No rescuer class yet (always shows 0)

See [docs/6-evaluation.md](docs/6-evaluation.md) for full analysis and [docs/8-troubleshooting.md](docs/8-troubleshooting.md) for the improvement roadmap.

---

## 🧠 Training Pipeline

```bash
# Full pipeline (download → convert → merge → train)
./venv/bin/python training/pipeline.py --epochs 100 --imgsz 1280

# Stage shortcuts
./venv/bin/python training/pipeline.py --download-only
./venv/bin/python training/pipeline.py --convert-only
./venv/bin/python training/pipeline.py --train-only
```

**Datasets:**
- **VisDrone 2019** — aerial drone benchmark, ~6,800 images
- **FloodNet** — Hurricane Harvey flood scenes (Kaggle)

Both are converted to YOLO format with 2-class mapping:

| VisDrone | → | AquaGuard |
|----------|---|-----------|
| pedestrian, people, bicycle | → | citizen |
| car, van, bus, truck, tricycle, awning-tricycle | → | vehicle |

After training, `best.pt` is auto-copied to `app/weights/<variant>.pt` so the app loads it immediately.

For GPU-accelerated training, use `training/colab_train.ipynb` on a Colab T4 runtime.

---

## 🌐 Deployment

### Hugging Face Spaces (Active)

**Live:** https://minhquan2512.huggingface.co/spaces/aquaguard-drone-cv

The Space repo lives in `aquaguard-drone-cv/`. Sync after local edits:

```bash
cp app/app.py aquaguard-drone-cv/
cp app/custom.css aquaguard-drone-cv/
cp app/requirements.txt aquaguard-drone-cv/
cd aquaguard-drone-cv && git add . && git commit && git push
```

**Binary weights cannot be committed** to the HF repo. `get_model_path()` auto-downloads base weights from Ultralytics releases on cold start.

### Local Development

```bash
./venv/bin/python app/app.py        # http://localhost:7860
./venv/bin/ruff check .             # Lint
```

---

## 📁 Project Structure

```
app/                    Gradio web app (UI + detection pipeline)
training/               Full ML pipeline (download → convert → merge → train)
  ├── pipeline.py       Local CPU training
  └── colab_train.ipynb GPU training on Colab T4
experiments/            Training run outputs (best.pt, plots, results.csv per variant)
docs/                   Full documentation
  ├── 1-explain.md      Project overview (non-technical)
  ├── 2-pipeline.md     Data processing flow
  ├── 3-model.md        YOLOv11 architecture & variants
  ├── 4-training.md     Hyperparameters & experiments
  ├── 5-dataset.md      Dataset sources & class mapping
  ├── 6-evaluation.md   Results & metrics analysis
  ├── 7-deployment.md   HF Spaces deployment guide
  └── 8-troubleshooting.md  Known issues & roadmap
notebooks/              End-to-end analysis notebooks
dataset/                YOLO format data (re-created by pipeline.py)
```

---

## 🛠️ Tech Stack

<p align="center">
  <img src="https://img.shields.io/badge/YOLOv11-Ultralytics-blue?logo=ultralytics&logoColor=white" alt="YOLOv11"/>
  <img src="https://img.shields.io/badge/Gradio-5.35-orange?logo=gradio&logoColor=white" alt="Gradio"/>
  <img src="https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/HuggingFace-Spaces-FFD21E?logo=huggingface&logoColor=black" alt="HF"/>
</p>

---

## 🙏 Credits & References

**Model:** [YOLOv11 by Ultralytics](https://docs.ultralytics.com) — modern, anchor-free, single-shot detector.

**Datasets:**
- [VisDrone 2019](https://github.com/VisDrone/VisDrone-Dataset) — aerial drone benchmark
- [FloodNet on Kaggle](https://www.kaggle.com/datasets/kushalbhattarai/floodnet) — Hurricane Harvey flood scenes

**Upstream inspiration:** Urban Disaster Monitor by Carolina Soares (6-class: civilian, rescuer, animal classes). AquaGuard simplifies to 2 flood-rescue classes and retrains from scratch. The original is preserved in `docs/evidence/reference/urban-disaster-monitor/`.

---

## 📚 More Documentation

- 📖 [docs/1-explain.md](docs/1-explain.md) — Non-technical overview
- 🔬 [docs/6-evaluation.md](docs/6-evaluation.md) — Full results & confusion matrices
- 🛠️ [docs/8-troubleshooting.md](docs/8-troubleshooting.md) — Known issues & roadmap
- 🏗️ [docs/2-pipeline.md](docs/2-pipeline.md) — Training pipeline deep dive

---

<p align="center">
  Built by <a href="https://github.com/MinhQuan2512">Nguyễn Minh Quân</a> · Part of the <strong>AquaGuard</strong> flood-rescue ecosystem
</p>
