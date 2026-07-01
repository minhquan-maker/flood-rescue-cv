# AquaGuard Drone CV

**Flood Rescue Detection System** — Computer vision for disaster response.

Detects citizens, rescuers, and vehicles in aerial drone footage using YOLOv11, built with Gradio.

## Quick Start

```bash
# Run the app (venv is at project root, already has all dependencies installed)
./venv/bin/python app/app.py
```

Opens at `http://localhost:7860`.

## Features

- **Image detection** — upload a photo, get bounding box detections
- **Video detection** — upload a video, get processed output with overlaid detections
- **Detection summary** — count of citizens, rescuers, and vehicles detected
- **Confidence threshold** — adjust detection sensitivity
- **Model selection** — choose between YOLOv11n/s/m/l variants

## Detection Classes

| Class | Description |
|-------|-------------|
| `citizen` | People needing rescue (in water, on rooftops) |
| `rescuer` | Rescue team members (life vest, uniform) |
| `vehicle` | Boats, trucks, rescue vehicles |

## Training

```bash
# Full pipeline (download VisDrone + FloodNet → convert → merge → train)
./venv/bin/python training/pipeline.py --epochs 100 --imgsz 1280

# Manual training (dataset must already exist)
./venv/bin/python training/train.py --model yolov11m --epochs 100
```

## Project Structure

```
.
├── app/                  ← Gradio web app
│   ├── app.py
│   ├── custom.css
│   └── weights/          ← model weights (yolov11{n,s,m,l}.pt)
├── training/             ← training entry points
│   ├── pipeline.py       ← full download → convert → merge → train
│   ├── train.py          ← manual training
│   └── colab_train.ipynb ← Colab GPU path
├── dataset/              ← YOLO training data
├── experiments/          ← training outputs (best.pt + plots + csv)
├── notebooks/            ← tutorial/analysis notebooks
├── examples/             ← 40 sample images
├── venv/                 ← shared Python environment
└── reference/            ← upstream source (read-only)
```

See `CLAUDE.md` for full architecture, dataset pipeline, and class-mapping details.

## Deployment

### Local
```bash
./venv/bin/python app/app.py          # Gradio app at :7860
python download_weights.py             # Download model weights if not present
```

### Vercel (Serverless)

> **Note:** YOLO model inference is compute-intensive. Serverless functions have a 10–60s timeout — this is best suited for small models (YOLOv11n/s) and small inputs. For production use, consider [Hugging Face Spaces](https://huggingface.co/new-space) (native Gradio hosting, GPU available) or [Render](https://render.com) (persistent server, GPU support).

```bash
# 1. Install Vercel CLI
npm i -g vercel

# 2. Download weights (required — not in git)
python download_weights.py

# 3. Deploy
vercel --prod
```

Environment variables: `VERCEL=yes` is set automatically by the platform.

### Hugging Face Spaces (Recommended for Gradio)
```bash
# Clone to HF Space
huggingface-cli repo create flood-rescue-cv --type space
git clone https://huggingface.co/spaces/<your-username>/flood-rescue-cv
# Copy app/, training/, download_weights.py, requirements.txt into the Space
python download_weights.py
git push
```

## Credits

Based on [Urban Disaster Monitor](https://github.com/carolinasoares/urban-disaster-monitor) by Carolina Soares et al. Retrained and restyled for AquaGuard flood rescue missions.