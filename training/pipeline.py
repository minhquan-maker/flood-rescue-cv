"""
Download, convert, merge, and train YOLOv11 for AquaGuard flood rescue detection.
Datasets: VisDrone (aerial drone) + FloodNet (flood disaster scenes).

Usage:
    python prepare_and_train.py --epochs 100 --imgsz 1280
    python prepare_and_train.py --download-only
    python prepare_and_train.py --train-only
"""

import argparse
import subprocess
import zipfile
import shutil
from pathlib import Path


# ── Configuration ──────────────────────────────────────────────────────

VISDRONE_URL = "https://github.com/VisDrone/VisDrone-Dataset/releases/download/0.0.2/VisDrone2019-DET-train.zip"
VISDRONE_VAL_URL = "https://github.com/VisDrone/VisDrone-Dataset/releases/download/0.0.2/VisDrone2019-DET-val.zip"
KAGGLE_DATASET = "kushalbhattarai/floodnet"
SCRIPT_DIR = Path(__file__).parent
DATASET_DIR = SCRIPT_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"


def download_visdrone(dest):
    """Download VisDrone training + validation sets."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    urls = {
        "VisDrone2019-DET-train.zip": VISDRONE_URL,
        "VisDrone2019-DET-val.zip": VISDRONE_VAL_URL,
    }

    for filename, url in urls.items():
        zip_path = dest / filename
        if zip_path.exists():
            print(f"  ✓ {filename} already downloaded")
            continue

        print(f"  ↓ Downloading {filename}...")
        for attempt in range(3):
            try:
                result = subprocess.run(
                    ["curl", "-L", "-o", str(zip_path), "--progress-bar", url],
                    capture_output=True
                )
                if result.returncode != 0:
                    raise RuntimeError(f"curl failed with code {result.returncode}")
                print(f"    Downloaded ({zip_path.stat().st_size / 1e9:.1f} GB)")
                break
            except Exception as e:
                if attempt < 2:
                    print(f"    Attempt {attempt+1} failed, retrying...")
                else:
                    print(f"    FAILED after 3 attempts: {e}")
                    return False
    return True


def download_floodnet(dest):
    """Download FloodNet from Kaggle."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    zip_path = dest / "floodnet.zip"
    if zip_path.exists() and zip_path.stat().st_size > 1000:
        print("  ✓ FloodNet already downloaded")
        return True

    print("  ↓ Downloading FloodNet via Kaggle CLI...")
    try:
        subprocess.run(["kaggle", "--version"], capture_output=True, check=True)
    except FileNotFoundError:
        print("    FAILED: kaggle CLI not installed. Install with: pip install kaggle")
        return False
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", KAGGLE_DATASET, "-p", str(dest), "--unzip"],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        print(f"    FAILED: {result.stderr}")
        return False
    print("    Downloaded and extracted")
    return True


def extract_visdrone(downloaded_dir):
    """Extract VisDrone zips into organized folder structure."""
    extracted_dir = downloaded_dir / "visdrone"
    if extracted_dir.exists() and any(extracted_dir.iterdir()):
        print("  ✓ VisDrone already extracted")
        return extracted_dir

    extracted_dir.mkdir(parents=True, exist_ok=True)
    for zip_file in downloaded_dir.glob("VisDrone*.zip"):
        print(f"  📦 Extracting {zip_file.name}...")
        with zipfile.ZipFile(zip_file, 'r') as z:
            z.extractall(extracted_dir)

    # VisDrone extracts into VisDrone2019-DET-train/ etc.
    # Normalize: create visdrone/train/ and visdrone/val/ structure
    train_src = extracted_dir / "VisDrone2019-DET-train"

    # Already organized if these exist
    if (train_src / "annotations").exists():
        print("  ✓ VisDrone structure looks correct")
    else:
        # VisDrone may extract with nested dirs — find the actual structure
        for p in extracted_dir.rglob("annotations"):
            if p.is_dir() and (p.parent / "sequences").exists():
                print(f"  ✓ Found VisDrone data at: {p.parent}")
                return p.parent

    return extracted_dir


# ── Class Mapping ──────────────────────────────────────────────────────

# VisDrone class IDs → AquaGuard classes
# VisDrone: 0=pedestrian, 1=people, 2=bicycle, 3=car, 4=van, 5=bus, 6=truck,
#           7=tricycle, 8=awning-tricycle, 9=others
VISDRONE_MAP = {
    0: 0,  # pedestrian → citizen
    1: 0,  # people → citizen
    2: 0,  # bicycle → citizen
    3: 1,  # car → vehicle
    4: 1,  # van → vehicle
    5: 1,  # bus → vehicle
    6: 1,  # truck → vehicle
    7: 1,  # tricycle → vehicle
    8: 1,  # awning-tricycle → vehicle
    # 9: others → skip (not mapped)
}

AG_CLASSES = ["citizen", "vehicle"]


def convert_visdrone(src_dir, output_dir):
    """Convert VisDrone annotations to YOLO format with AquaGuard class IDs."""
    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)

    count = 0
    skipped = 0

    # VisDrone structure: src_dir/{train,val}/sequences/*.{jpg,mp4} + annotations/*.{txt}
    for subset in ["train", "val"]:
        subset_dir = Path(src_dir) / f"VisDrone2019-DET-{subset}"
        if not subset_dir.exists():
            # Try alternate structure
            subset_dir = Path(src_dir) / subset
        if not subset_dir.exists():
            print(f"  ⚠ Could not find {subset} split in {src_dir}")
            continue

        images_dir = subset_dir / "sequences"
        annotations_dir = subset_dir / "annotations"

        if not images_dir.exists() or not annotations_dir.exists():
            print(f"  ⚠ Expected dirs missing in {subset_dir}:")
            print(f"    images: {images_dir.exists()}, annotations: {annotations_dir.exists()}")
            continue

        img_cache = {}  # cache image dimensions: path -> (w, h)

        for ann_file in sorted(annotations_dir.glob("*.txt")):
            # Find matching image
            stem = ann_file.stem
            image_file = None
            for ext in [".jpg", ".jpeg", ".png"]:
                candidate = images_dir / f"{stem}{ext}"
                if candidate.exists():
                    image_file = candidate
                    break

            if image_file is None:
                skipped += 1
                continue

            # Convert annotations
            lines = []
            with open(ann_file, "r") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 10:
                        continue

                    # VisDrone format: [bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion]
                    x = float(parts[0])
                    y = float(parts[1])
                    w = float(parts[2])
                    h = float(parts[3])
                    score = float(parts[4])
                    category = int(parts[5])

                    # Skip ignored (score == 0 means ignored region)
                    if score == 0:
                        continue

                    # A box with no width or height is not a valid YOLO label
                    if w <= 0 or h <= 0:
                        skipped += 1
                        continue

                    # Map class
                    if category not in VISDRONE_MAP:
                        skipped += 1
                        continue

                    # Convert to YOLO: class x_center y_center width height (normalized)
                    if image_file not in img_cache:
                        img_cache[image_file] = get_image_size(image_file)
                    img_w, img_h = img_cache[image_file]
                    if img_w == 0 or img_h == 0:
                        skipped += 1
                        continue

                    x_center = (x + w / 2) / img_w
                    y_center = (y + h / 2) / img_h
                    norm_w = w / img_w
                    norm_h = h / img_h

                    # Clamp values
                    x_center = max(0, min(1, x_center))
                    y_center = max(0, min(1, y_center))
                    norm_w = max(0, min(1, norm_w))
                    norm_h = max(0, min(1, norm_h))

                    new_class = VISDRONE_MAP[category]
                    lines.append(f"{new_class} {x_center:.6f} {y_center:.6f} {norm_w:.6f} {norm_h:.6f}")

            if not lines:
                skipped += 1
                continue

            # Copy image and write label
            new_name = f"visdrone_{stem}"
            shutil.copy2(image_file, output_dir / "images" / f"{new_name}{image_file.suffix}")
            with open(output_dir / "labels" / f"{new_name}.txt", "w") as f:
                f.write("\n".join(lines) + "\n")
            count += 1

    print(f"  Converted {count} images, skipped {skipped}")
    return count


def get_image_size(image_path):
    """Get image dimensions using PIL (fast, no full decode)."""
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            return img.size
    except Exception:
        pass
    return 0, 0


def convert_floodnet(src_dir, output_dir):
    """Convert FloodNet annotations (already YOLO format) to AquaGuard classes."""
    output_dir = Path(output_dir)
    (output_dir / "images").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels").mkdir(parents=True, exist_ok=True)

    count = 0
    skipped = 0

    src_dir = Path(src_dir)

    # FloodNet structure varies — find images and labels
    # Common patterns: images/ + labels/ or train/images/ + train/labels/
    images_dirs = list(src_dir.rglob("images"))
    labels_dirs = list(src_dir.rglob("labels"))

    # Try to match images dirs with labels dirs (same parent)
    matched = []
    for img_dir in images_dirs:
        if not img_dir.is_dir():
            continue
        for lbl_dir in labels_dirs:
            if lbl_dir.is_dir() and lbl_dir.parent == img_dir.parent:
                matched.append((img_dir, lbl_dir))
                break

    if not matched:
        # Fallback: look for flat structure
        all_images = list(src_dir.rglob("*.jpg")) + list(src_dir.rglob("*.png"))
        # Find corresponding labels
        for img in all_images:
            # FloodNet labels might be in same dir or parallel labels/ dir
            lbl = img.with_suffix(".txt")
            if not lbl.exists():
                continue
            converted = convert_floodnet_label(lbl, output_dir, img, count)
            if converted:
                count += 1
            else:
                skipped += 1
        print(f"  Converted {count} images, skipped {skipped}")
        return count

    for img_dir, lbl_dir in matched:
        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            # Find matching image
            image_file = None
            for ext in [".jpg", ".jpeg", ".png"]:
                candidate = img_dir / f"{lbl_file.stem}{ext}"
                if candidate.exists():
                    image_file = candidate
                    break

            if image_file is None:
                skipped += 1
                continue

            converted = convert_floodnet_label(lbl_file, output_dir, image_file, count)
            if converted:
                count += 1
            else:
                skipped += 1

    print(f"  Converted {count} images, skipped {skipped}")
    return count


def convert_floodnet_label(lbl_file, output_dir, image_file, index):
    """Convert a single FloodNet label to AquaGuard format."""
    lines = []

    # First, read FloodNet's class names from data.yaml if available
    floodnet_yaml = lbl_file.parent.parent / "data.yaml"
    floodnet_classes = {}
    if floodnet_yaml.exists():
        import yaml
        with open(floodnet_yaml) as f:
            data = yaml.safe_load(f)
            if "names" in data:
                for i, name in enumerate(data["names"]):
                    floodnet_classes[i] = name.lower()
    else:
        if index == 0:
            print("    ⚠ FloodNet data.yaml not found — using fallback class mapping (cls_id 0→citizen, 1→vehicle)")

    with open(lbl_file) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue

            try:
                cls_id = int(parts[0])
                coords = parts[1:5]
            except (ValueError, IndexError):
                continue

            # Map FloodNet class
            class_name = floodnet_classes.get(cls_id, "")
            new_class = map_floodnet_class(class_name, cls_id)

            if new_class is None:
                continue  # Skip unmapped classes

            lines.append(f"{new_class} {' '.join(coords)}")

    if not lines:
        return False

    # Copy image and write label
    new_name = f"floodnet_{index:05d}_{image_file.stem}"
    shutil.copy2(image_file, output_dir / "images" / f"{new_name}{image_file.suffix}")
    with open(output_dir / "labels" / f"{new_name}.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    return True


def map_floodnet_class(class_name, cls_id):
    """Map FloodNet class to AquaGuard class ID. Returns None to skip."""
    # FloodNet class names (common ones)
    person_classes = {"person", "people", "pedestrian", "human", "drowning", "flood_victim"}
    vehicle_classes = {"car", "truck", "bus", "van", "vehicle", "boat", "motorcycle", "bicycle", "auto_rickshaw"}

    class_lower = class_name.lower().strip()

    if class_lower in person_classes or cls_id == 0:
        return 0  # citizen
    elif class_lower in vehicle_classes or cls_id == 1:
        return 1  # vehicle
    else:
        return None  # skip


# ── Merge Dataset ──────────────────────────────────────────────────────

def merge_dataset(sources, output_dir, split_ratio=(0.8, 0.1, 0.1)):
    """Merge multiple converted datasets into unified train/val/test splits."""
    import random

    output_dir = Path(output_dir)

    # Clean existing splits to prevent duplicates on re-runs
    for split in ["train", "valid", "test"]:
        for subdir in ["images", "labels"]:
            split_path = output_dir / split / subdir
            if split_path.exists():
                for f in split_path.iterdir():
                    f.unlink()
            split_path.mkdir(parents=True, exist_ok=True)

    # Collect all images with their labels
    all_pairs = []
    for src in sources:
        src = Path(src)
        images_dir = src / "images"
        labels_dir = src / "labels"

        if not images_dir.exists():
            continue

        for img_file in sorted(images_dir.iterdir()):
            if img_file.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
                continue
            label_file = labels_dir / f"{img_file.stem}.txt"
            if label_file.exists():
                all_pairs.append((img_file, label_file))

    if not all_pairs:
        print("  ⚠ No image-label pairs found!")
        return 0

    # Shuffle and split
    random.seed(42)
    random.shuffle(all_pairs)

    n = len(all_pairs)
    n_train = int(n * split_ratio[0])
    n_val = int(n * split_ratio[1])

    splits = {
        "train": all_pairs[:n_train],
        "valid": all_pairs[n_train:n_train + n_val],
        "test": all_pairs[n_train + n_val:],
    }

    total = 0
    for split_name, pairs in splits.items():
        for i, (img, lbl) in enumerate(pairs):
            new_img = output_dir / split_name / "images" / f"{split_name}_{i:06d}{img.suffix}"
            new_lbl = output_dir / split_name / "labels" / f"{split_name}_{i:06d}.txt"
            shutil.copy2(img, new_img)
            shutil.copy2(lbl, new_lbl)
            total += 1

        print(f"  {split_name}: {len(pairs)} images")

    return total


def update_data_yaml(output_dir):
    """Write the data.yaml for merged dataset."""
    output_dir = Path(output_dir)
    yaml_path = output_dir / "data.yaml"

    content = f"""train: {output_dir}/train/images
val: {output_dir}/valid/images
test: {output_dir}/test/images

nc: 2
names: ['citizen', 'vehicle']
"""
    with open(yaml_path, "w") as f:
        f.write(content)

    print(f"  ✓ Written {yaml_path}")
    return yaml_path


# ── Train ──────────────────────────────────────────────────────────────

def train_model(data_yaml, epochs=100, imgsz=1280, batch=16, model_name="yolov11m"):
    """Train YOLOv11 on the merged dataset. Falls back to CPU with batch=4 if no GPU."""
    import torch
    from ultralytics import YOLO

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        batch = min(batch, 4)
        print(f"  ⚠ No GPU detected — falling back to CPU with batch={batch}")

    print(f"  Training {model_name} for {epochs} epochs at {imgsz}px...")
    print(f"  Dataset: {data_yaml}")
    print(f"  Batch size: {batch}")
    print(f"  Device: {device}")

    model = YOLO(f"{model_name}.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        name="aquaguard-v1",
        project=str(SCRIPT_DIR / "runs"),
    )

    best_weights = SCRIPT_DIR / "runs" / "aquaguard-v1" / "weights" / "best.pt"
    if best_weights.exists():
        dest = SCRIPT_DIR.parent / "app" / "weights" / f"{model_name}.pt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, dest)
        print(f"  ✓ Copied best weights to {dest}")

    return results


# ── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="AquaGuard dataset pipeline")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=1280, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model", default="yolov11m", help="Model variant")
    parser.add_argument("--download-only", action="store_true", help="Only download datasets")
    parser.add_argument("--convert-only", action="store_true", help="Only convert (skip download, skip merge+train)")
    parser.add_argument("--train-only", action="store_true", help="Only train (skip download+convert, do merge+train)")
    args = parser.parse_args()

    raw_dir = DATASET_DIR / "raw"
    merged_dir = DATASET_DIR  # merge directly into dataset/

    # Step 1: Download
    do_download = not args.train_only and not args.convert_only
    if do_download:
        print("Step 1: Downloading datasets...")
        print("  VisDrone:")
        if not download_visdrone(raw_dir):
            print("  ⚠ VisDrone download failed, continuing with FloodNet only")

        print("  FloodNet:")
        if not download_floodnet(raw_dir):
            print("  ⚠ FloodNet download failed, continuing with VisDrone only")

        if args.download_only:
            print("\nDone (download only). Check dataset/raw/")
            return

    # Step 2: Extract
    do_convert = not args.train_only and not args.download_only
    if do_download or do_convert:
        print("\nStep 2: Extracting VisDrone...")
        visdrone_extracted = extract_visdrone(raw_dir)

        # Step 3: Convert
        print("\nStep 3: Converting annotations...")
        visdrone_converted = DATASET_DIR / "visdrone_converted"
        floodnet_converted = DATASET_DIR / "floodnet_converted"

        print("  VisDrone:")
        convert_visdrone(visdrone_extracted, visdrone_converted)

        print("  FloodNet:")
        floodnet_raw = raw_dir
        for p in raw_dir.rglob("data.yaml"):
            floodnet_raw = p.parent
            break
        convert_floodnet(floodnet_raw, floodnet_converted)

        if args.convert_only:
            print("\nDone (convert only). Check dataset/visdrone_converted/ and dataset/floodnet_converted/")
            return

    # Step 4: Merge
    print("\nStep 4: Merging datasets...")
    sources = []
    visdrone_converted = DATASET_DIR / "visdrone_converted"
    floodnet_converted = DATASET_DIR / "floodnet_converted"
    if visdrone_converted.exists():
        sources.append(visdrone_converted)
    if floodnet_converted.exists():
        sources.append(floodnet_converted)

    if not sources:
        print("  ⚠ No converted datasets found. Run without --train-only first.")
        return

    total = merge_dataset(sources, merged_dir)
    if total == 0:
        print("  ⚠ No data to train on!")
        return

    # Step 5: Update data.yaml
    print("\nStep 5: Updating data.yaml...")
    data_yaml = update_data_yaml(merged_dir)

    # Step 6: Train
    print("\nStep 6: Training model...")
    train_model(data_yaml, args.epochs, args.imgsz, args.batch, args.model)

    print("\n✅ Pipeline complete!")


if __name__ == "__main__":
    main()
