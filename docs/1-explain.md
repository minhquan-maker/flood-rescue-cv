# 1 — Explain: What AquaGuard Drone CV Does

> A non-technical overview of the system.

---

## The Problem

During floods, rescue teams need to locate stranded people and vehicles quickly. Manually scanning drone footage is slow and error-prone — especially when there are hundreds of frames to review.

## The Solution

AquaGuard Drone CV is an **AI-powered flood rescue detection system**. Feed it an image or video from a drone flying over a flood, and it draws bounding boxes around people and vehicles it finds, labeling each one with a confidence score.

The web interface (built with Gradio) is a thin front-end. All the heavy lifting is done by a **YOLOv11** model — an object detection AI trained specifically on aerial/drone perspectives.

## How It Works (30-Second Version)

**YOLO** (You Only Look Once) is a computer vision model. Instead of generating text like ChatGPT, it looks at a picture and answers: *"Where are the objects and what are they?"*

Two phases:

1. **Training** — show the model thousands of labeled images ("this box contains a person") until it learns the pattern.
2. **Inference** — give it a new image it has never seen, and it predicts bounding boxes + labels + confidence scores in real-time.

Output: boxes with labels like `citizen 0.81` (81% confident that box contains a person).

## What It Detects

| Class | What it means | Example |
|-------|---------------|---------|
| **citizen** | People needing rescue | On rooftops, in water, stranded |
| **vehicle** | Cars, boats, trucks, buses | Partially submerged, floating |

The UI also shows a **rescuer** column, but this class has **no training data** — it always shows 0. The slot is reserved for future training with a rescue-worker dataset.

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Model | YOLOv11 (Ultralytics) — 4 size variants |
| Framework | Python + OpenCV + PIL |
| Web UI | Gradio (custom theme, dark mode) |
| Training | Google Colab (T4 GPU) + local pipeline |
| Deployment | Hugging Face Spaces |

## Project History

Originally based on "Urban Disaster Monitor" by Carolina Soares (6-class: civilian, rescuer, cat, cow, dog, horse). AquaGuard simplifies to **2 flood-rescue-relevant classes** and retrains from scratch on drone + flood datasets. The original is preserved in `docs/evidence/reference/urban-disaster-monitor/`.
