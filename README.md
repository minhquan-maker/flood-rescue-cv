# AquaGuard Drone CV

**Real-time object detection for flood rescue missions.**

YOLOv11-powered computer vision that identifies citizens, rescuers, and vehicles in aerial drone footage — giving rescue teams the situational awareness they need when seconds matter.

```
Drone footage  →  [AquaGuard CV]  →  Detection overlay + count summary
                                    citizen / rescuer / vehicle
```

---

## Quick Start

```bash
git clone https://github.com/minhquan-maker/flood-rescue-cv.git
cd flood-rescue-cv

# Download model weights (required once)
python download_weights.py

# Launch
./venv/bin/python app/app.py
```

Opens at **[http://localhost:7860](http://localhost:7860)** — supports image and video upload.

---

## What It Does

**Input:** aerial drone photo or video (any format Gradio supports — JPG, PNG, MP4, MOV, AVI)

**Output:** annotated media with bounding boxes + a detection summary panel

| Detection | When it matters |
|-----------|-----------------|
| `citizen` | Locate people stranded in floodwater, on rooftops, or rooftops |
| `rescuer` | Track rescue team members for coordination *(requires dedicated dataset)* |
| `vehicle` | Identify boats, trucks, and rescue vehicles in the operational area |

**Model variants:** YOLOv11n / s / m / l — trade off speed vs. accuracy. Default is **YOLOv11s** for the best balance.

---

## Architecture

```
app/
├── app.py          Gradio 5.35 UI + detection pipeline
└── custom.css      Theme (Plus Jakarta Sans, Syne, dark/light/system)
training/
├── pipeline.py     Download VisDrone + FloodNet → convert → merge → train
├── train.py        Manual training entry
└── colab_train.ipynb  Colab GPU path (recommended for full training)
```

**Detection pipeline:**
1. Load YOLOv11 weights (falls back to base model if fine-tuned weights not found)
2. Run inference with configurable confidence threshold
3. Remap source classes → AquaGuard classes (e.g. VisDrone `pedestrian` → `citizen`)
4. Render labeled bounding boxes with class color coding
5. Return annotated media + HTML summary panel

---

## Training Your Own Model

```bash
# Full pipeline — VisDrone + FloodNet → YOLO format → merge → train
./venv/bin/python training/pipeline.py --epochs 100 --imgsz 1280 --model yolov11s

# Train only (requires dataset/ to exist)
./venv/bin/python training/train.py --model yolov11m --epochs 100
```

Training outputs (`best.pt`, confusion matrix, mAP plots) land in `experiments/<variant>/`. The app auto-detects and uses fine-tuned weights if present.

**Recommended:** Run the full pipeline on [Google Colab](training/colab_train.ipynb) with a free T4 GPU (~40 min for 100 epochs on 1280px images).

---

## Deployment

| Platform | Best for | Notes |
|----------|----------|-------|
| **Hugging Face Spaces** | Free GPU, easy sharing | Native Gradio hosting — recommended |
| **Vercel** | Quick demos, serverless | YOLOv11n/s only; inference timeout limits apply |
| **Render** | Persistent server, GPU | Long-running inference; full model support |
| **Local** | Development, private use | Full speed, no limits |

### Hugging Face Spaces (recommended)

```bash
huggingface-cli repo create flood-rescue-cv --type space
git clone https://huggingface.co/spaces/<username>/flood-rescue-cv
# Copy app/, training/, download_weights.py, requirements.txt into the Space
python download_weights.py
git add . && git commit && git push
```

### Vercel

```bash
npm i -g vercel
python download_weights.py
vercel --prod
```

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| UI | Gradio 5.35 |
| Model | YOLOv11 (Ultralytics) |
| Training data | VisDrone + FloodNet |
| Fonts | Plus Jakarta Sans, Syne |
| Inference | PyTorch, OpenCV |

---

## Credits

Based on [Urban Disaster Monitor](https://github.com/carolinasoares/urban-disaster-monitor) by [Carolina Soares et al.](https://github.com/carolinasoares) — dataset retargeted and model retrained for AquaGuard flood rescue operations.
