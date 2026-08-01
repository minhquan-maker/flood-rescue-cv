# 3 — Model: YOLOv11 Architecture & Variants

> Understanding the detection model and choosing the right variant.

---

## YOLOv11 Overview

YOLOv11 is the latest iteration of the YOLO (You Only Look Once) object detection family, developed by [Ultralytics](https://docs.ultralytics.com). Unlike two-stage detectors (R-CNN etc.), YOLO processes the entire image in a single forward pass, making it fast enough for real-time applications.

Key characteristics:
- Single-shot detector (one neural network pass)
- Anchor-free architecture (improved over older YOLO versions)
- Supports detection, segmentation, classification, pose estimation
- Native support for export to TensorRT, ONNX, CoreML, TFLite

## Model Variants

Ultralytics provides 4 YOLOv11 sizes — trade-off between speed and accuracy:

| Variant | Params | File Size | Speed (ms) | mAP@0.5 | mAP@50-95 | Best For |
|---------|--------|-----------|------------|---------|-----------|----------|
| **yolov11n** (nano) | 2.6M | 5.2 MB | ~1.5 | 85.3% | 49.6% | Real-time on edge devices |
| **yolov11s** (small) | 9.4M | 18.2 MB | ~2.8 | **86.9%** | **52.3%** | **Best accuracy** |
| **yolov11m** (medium) | 20.1M | 38.6 MB | ~5.0 | 86.2% | 51.7% | Balanced speed/accuracy |
| **yolov11l** (large) | 25.3M | 48.8 MB | ~6.6 | 86.1% | 51.7% | Diminishing returns vs medium |

> Results from merged VisDrone + FloodNet, 50 epochs, 640×640 input.

### Key Observations

1. **Small variant wins on accuracy** — yolov11s achieves the highest mAP@0.5 (86.9%) and mAP@50-95 (52.3%)
2. **Diminishing returns above Small** — Medium and Large don't improve meaningfully over Small
3. **Nano is competitive** — only 1.6% lower mAP than Small, but 3× smaller and faster
4. **The default in the UI is Medium** — but Small would be the better choice for accuracy

## How Detection Works

1. **Input**: Image resized to target resolution (640×640 or 1280×1280)
2. **Backbone**: CSPDarknet feature extractor → multi-scale feature maps
3. **Neck**: PANet (Path Aggregation Network) → fuses features from different scales
4. **Head**: Predicts bounding boxes, class probabilities, and objectness scores
5. **Post-processing**: NMS (Non-Maximum Suppression) with IoU threshold 0.7 → removes overlapping boxes
6. **Output**: List of `{bbox, class, confidence}` tuples

## Inference in AquaGuard

The Gradio app loads a model variant and runs inference:

```python
model = YOLO("app/weights/yolov11m.pt")
results = model(image, conf=0.30)  # confidence threshold
```

- Default confidence threshold: **0.30** (permissive — catches more objects, more false positives)
- For each detection: draw colored bounding box + label via OpenCV
- Colors: citizen = red, vehicle = yellow, future classes = green/blue

## Video Processing

For video input, detection runs on every **3rd frame** (`frame_skip=3`):
- Frames 1, 4, 7, ... → run YOLO inference
- Frames 2, 3, 5, 6, ... → reuse the last annotated frame
- This balances speed vs. smoothness
- Output written as temp MP4 with `mp4v` codec

## Choosing a Variant

| Scenario | Recommended |
|----------|------------|
| Real-time on drone/Jetson | yolov11n (smallest, fastest) |
| Best accuracy | yolov11s (highest mAP) |
| General use / default | yolov11s or yolov11m |
| Edge deployment with TensorRT | yolov11n (best size/performance ratio) |
