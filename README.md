# AquaGuard Drone CV

**Real-time object detection for flood rescue missions.**

YOLOv11-powered computer vision that identifies citizens, rescuers, and vehicles in aerial drone footage — giving rescue teams the situational awareness they need when seconds matter.

![AquaGuard Drone CV — Detection Demo](readme-demo.jpg)

---

## How it works

```
Drone footage  →  [AquaGuard CV]  →  Detection overlay + count summary
                                    citizen / rescuer / vehicle
```

**Input:** aerial photo or video — JPG, PNG, MP4, MOV, AVI
**Output:** annotated media with labeled bounding boxes + a detection summary panel

---

## What it detects

| | |
|---|---|
| **Citizen** | People stranded in floodwater, on rooftops, or in danger zones |
| **Rescuer** | Rescue team members for coordination *(model in progress)* |
| **Vehicle** | Boats, trucks, and rescue vehicles in the operational area |

---

## Features

| Image Detection | Video Detection | Live Summary | Model Selection |
|:---:|:---:|:---:|:---:|
| Upload any photo | Process full video files | Count + confidence per class | YOLOv11n / s / m / l |

---

## Model variants

| Model | Speed | Accuracy | Best for |
|:---:|:---:|:---:|:---|
| **YOLOv11n** | Fastest | Good | Edge devices, quick demos |
| **YOLOv11s** | Fast | **Best balance** | General use — **recommended** |
| **YOLOv11m** | Medium | Higher | When accuracy matters more |
| **YOLOv11l** | Slower | Highest | Maximum precision |

---

## Deployment

| Platform | Best for | Notes |
|----------|----------|-------|
| **Hugging Face Spaces** | Free GPU, easy sharing | Native Gradio hosting — recommended |
| Vercel | Quick demos, serverless | Timeout limits apply |
| Local | Development | Full speed, no limits |

### Hugging Face Spaces

```bash
huggingface-cli repo create flood-rescue-cv --type space
git clone https://huggingface.co/spaces/<username>/flood-rescue-cv
# Copy app/, training/, download_weights.py, requirements.txt into the Space
python download_weights.py
git add . && git commit && git push
```

---

## Tech stack

![Gradio](https://img.shields.io/badge/Gradio-5.35-orange) ![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.7-red) ![OpenCV](https://img.shields.io/badge/OpenCV-4.11-green) ![Dataset](https://img.shields.io/badge/Dataset-VisDrone%20%2B%20FloodNet-purple)
