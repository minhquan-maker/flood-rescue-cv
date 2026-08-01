# 4 — Training: Configurations & Experiments

> Hyperparameters, training runs, and how to reproduce results.

---

## Training Runs Summary

Two distinct training campaigns have been conducted:

### Campaign 1: Merged Dataset (Local Pipeline)

| Parameter | Value |
|-----------|-------|
| Dataset | VisDrone + FloodNet merged |
| Split | 80/10/10 (train/val/test) |
| Epochs | 50 |
| Image size | 640×640 |
| Batch size | 16 |
| Variants trained | yolov11n, yolov11s, yolov11m, yolov11l |
| Training time | ~43 min (nano) to ~109 min (large) |
| Hardware | CPU (local) |

### Campaign 2: VisDrone Only (Colab)

| Parameter | Value |
|-----------|-------|
| Dataset | VisDrone2019 only (train + val) |
| Epochs | 100 |
| Image size | 640×640 |
| Batch size | 16 |
| Variant | yolov11n only |
| Hardware | Google Colab T4 GPU |
| Notebook | `training/colab_train.ipynb` |

## Hyperparameters (from args.yaml)

All variants share the same training configuration:

### Optimization

| Parameter | Value | Description |
|-----------|-------|-------------|
| optimizer | auto (SGD) | Stochastic Gradient Descent |
| lr0 | 0.01 | Initial learning rate |
| lrf | 0.01 | Final learning rate (cosine schedule) |
| momentum | 0.937 | SGD momentum |
| weight_decay | 0.0005 | L2 regularization |
| warmup_epochs | 3.0 | Linear warmup before full LR |
| warmup_momentum | 0.8 | Warmup momentum start |
| warmup_bias_lr | 0.1 | Warmup bias learning rate |
| nbs | 64 | Nominal batch size (gradient accumulation target) |

### Loss Weights

| Parameter | Value |
|-----------|-------|
| box | 7.5 |
| cls | 0.5 |
| dfl | 1.5 |

### Data Augmentation

| Parameter | Value | Description |
|-----------|-------|-------------|
| hsv_h | 0.015 | Hue shift |
| hsv_s | 0.7 | Saturation shift |
| hsv_v | 0.4 | Value shift |
| degrees | 0.0 | Rotation (disabled) |
| translate | 0.1 | Translation |
| scale | 0.5 | Scale jitter |
| fliplr | 0.5 | Horizontal flip (50%) |
| flipud | 0.0 | Vertical flip (disabled) |
| mosaic | 1.0 | Mosaic augmentation (enabled) |
| erasing | 0.4 | Random erasing (40%) |
| auto_augment | randaugment | Auto augmentation policy |

### Validation

| Parameter | Value |
|-----------|-------|
| conf | null (uses per-image threshold) |
| iou | 0.7 |
| max_det | 300 |
| amp | true (mixed precision) |

## How to Reproduce

### Campaign 1 (Merged, 4 variants)

```bash
# Download + convert + merge + train all 4 variants
./venv/bin/python training/pipeline.py --epochs 50 --imgsz 640

# Results saved to:
#   experiments/yolov11{n,s,m,l}/best.pt
#   experiments/yolov11{n,s,m,l}/results.csv
#   experiments/yolov11{n,s,m,l}/args.yaml
```

### Campaign 2 (VisDrone-only, Colab)

1. Open `training/colab_train.ipynb` in Google Colab
2. Set runtime to T4 GPU
3. Run all cells sequentially
4. Download `best.pt` from `runs/detect/train/weights/`
5. Copy to `app/weights/yolov11n.pt`

### Command-line training (manual)

```bash
./venv/bin/python training/train.py
```

## Experiment Artifacts

Each variant's output is saved in `experiments/yolov11{variant}/`:

| File | Description |
|------|-------------|
| `best.pt` | Best checkpoint (highest mAP) |
| `args.yaml` | Full hyperparameter config |
| `results.csv` | Per-epoch metrics (loss, P, R, mAP) |
| `results.png` | Training curves (loss + metrics) |
| `loss.png` | Loss curves only |
| `metricas.png` | Metrics over epochs |
| `confusion_matrix.png` | Absolute confusion matrix |
| `confusion_matrix_normalized.png` | Normalized confusion matrix |
| `Box{P,R,PR,F1}_curve.png` | Per-class precision/recall/F1 curves |
| `labels.jpg` | Class distribution |
| `val_batch{0,1,2}_labels.jpg` | Ground truth samples |
| `val_batch{0,1,2}_pred.jpg` | Prediction samples |
