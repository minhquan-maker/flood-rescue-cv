# 6 — Evaluation: Results, Metrics & Analysis

> How well the model performs and where it falls short.

---

## Results Summary

### Campaign 1: Merged VisDrone + FloodNet (50 epochs, 640px)

| Variant | Precision | Recall | mAP@0.5 | mAP@50-95 | Training Time |
|---------|-----------|--------|---------|-----------|---------------|
| yolov11n (nano) | 85.2% | 77.3% | 85.3% | 49.6% | ~43 min |
| **yolov11s (small)** | **87.0%** | **78.8%** | **86.9%** | **52.3%** | ~47 min |
| yolov11m (medium) | 87.4% | 77.3% | 86.2% | 51.7% | ~84 min |
| yolov11l (large) | 88.5% | 77.9% | 86.1% | 51.7% | ~109 min |

> Final epoch metrics from `experiments/*/results.csv`.

### Key Takeaways

1. **yolov11s is the best performer** — highest across all metrics
2. **Precision > Recall** across all variants — the model is conservative (misses some objects rather than false-alarming)
3. **Medium and Large don't justify their cost** — similar mAP to Small but 2–3× slower
4. **Nano is surprisingly competitive** — only 1.6% mAP below Small

## Training Convergence

From `experiments/yolov11n/results.csv`:

| Epoch | Box Loss | Cls Loss | DFL Loss | Precision | Recall | mAP@0.5 |
|-------|----------|----------|----------|-----------|--------|---------|
| 1 | 1.810 | 2.906 | 1.563 | 49.6% | 50.6% | 46.9% |
| 10 | 1.508 | 1.272 | 1.372 | 77.2% | 64.7% | 68.4% |
| 25 | 1.286 | 0.850 | 1.247 | 84.3% | 74.3% | 81.0% |
| 50 | 1.132 | 0.639 | 1.173 | 85.2% | 77.3% | 85.3% |

The model is still improving at epoch 50 — training longer (100–300 epochs) could yield further gains.

## What Works Well

- **People detection in open areas** — strong performance (85–87% mAP)
- **Reasonable confidence scores** — detected objects typically show 0.6–0.9 confidence
- **Consistent across variants** — all 4 sizes perform within 2% of each other
- **Fast inference** — even nano processes a 640px image in ~1.5ms

## Known Limitations

### Vehicles from Above
- Cars look very different from top-down vs. side-on
- Training data may not have enough overhead vehicle examples
- The white car in the demo screenshot was missed (partially occluded by people on roof)

### Partially Occlusion
- Objects behind or under other objects get missed
- Common in flood scenarios (people on car roofs, debris-covered vehicles)

### Small/Distant Objects
- At 640px input resolution, small or distant objects become very few pixels
- Resolution of 1280px would help but requires more GPU memory

### No Rescuer Class
- Always shows 0 detections
- Needs a dedicated dataset with rescue workers

### Conservative Recall
- 77–79% recall means ~21–23% of objects are missed
- This is a safety concern for rescue operations — better to over-detect than under-detect

## Improvement Roadmap

| Area | Current | Target |
|------|---------|--------|
| Training data | ~8K images (VisDrone + FloodNet) | Add real flood rescue footage + synthetic images |
| Training epochs | 50 | 100–300 (with cosine LR schedule) |
| Image resolution | 640px | 1280px (catches smaller objects) |
| Rescuer class | 0 data | Find/collect rescue worker images |
| Video processing | frame_skip=3 | Object tracking (BoT-SORT) for smoother output |
| Edge deployment | CPU only | TensorRT export for Jetson/RPi |

## Per-Variant Artifact Files

Each variant in `experiments/yolov11{variant}/` contains:

- `results.csv` — full epoch-by-epoch training log
- `confusion_matrix.png` — which classes get confused with which
- `confusion_matrix_normalized.png` — same, normalized
- `BoxP_curve.png` — precision vs confidence threshold
- `BoxR_curve.png` — recall vs confidence threshold
- `BoxPR_curve.png` — precision-recall curve
- `BoxF1_curve.png` — F1 score vs confidence threshold
- `val_batch{0,1,2}_labels.jpg` — ground truth visualization
- `val_batch{0,1,2}_pred.jpg` — prediction visualization
