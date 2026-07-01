"""
Train YOLOv11 model for AquaGuard flood rescue detection.
Usage (from project root): ./venv/bin/python training/train.py --epochs 100 --model yolov11m
"""

import argparse
from ultralytics import YOLO
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv11 for disaster detection")
    parser.add_argument("--model", default="yolov11m.pt",
                        help="Base model: yolov11n.pt, yolov11s.pt, yolov11m.pt, yolov11l.pt")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (use 8 if low memory)")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size (640 or 1280)")
    parser.add_argument("--data", default="dataset/data.yaml", help="Dataset config path")
    parser.add_argument("--name", default="my-model", help="Experiment name")
    args = parser.parse_args()

    print(f"Training {args.model} for {args.epochs} epochs...")
    print(f"Dataset: {args.data}")
    print(f"Image size: {args.imgsz}")
    print(f"Batch size: {args.batch}")
    print("-" * 50)

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
    )

    print("-" * 50)
    print(f"Training complete! Best weights: runs/detect/{args.name}/weights/best.pt")
    print("Copy best.pt to models/ folder to use in the app.")


if __name__ == "__main__":
    main()
