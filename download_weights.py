#!/usr/bin/env python3
"""
Download YOLOv11 base weights into app/weights/ for deployment.
Run once after clone/push: python download_weights.py
"""
import urllib.request
from pathlib import Path

WEIGHTS_DIR = Path(__file__).parent / "app" / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "yolov11n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov11n.pt",
    "yolov11s.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov11s.pt",
    "yolov11m.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov11m.pt",
    "yolov11l.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov11l.pt",
}

for name, url in MODELS.items():
    dest = WEIGHTS_DIR / name
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"  {name} already exists ({dest.stat().st_size / 1e6:.1f} MB), skipping")
        continue
    print(f"  Downloading {name}...")
    urllib.request.urlretrieve(url, dest)
    print(f"  {name} done ({dest.stat().st_size / 1e6:.1f} MB)")

print("\nAll weights downloaded.")
