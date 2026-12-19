"""Unit tests for the dataset pipeline in training/pipeline.py.

These tests use only the standard library, Pillow and pytest, so they run
quickly in CI without downloading datasets or installing YOLO/torch.
"""
import pipeline
import pytest
from PIL import Image

# ── map_floodnet_class ─────────────────────────────────────────────────

@pytest.mark.parametrize("name", ["person", "People", "  pedestrian ", "flood_victim"])
def test_person_names_map_to_citizen(name):
    assert pipeline.map_floodnet_class(name, 99) == 0


@pytest.mark.parametrize("name", ["car", "Truck", "boat", "auto_rickshaw"])
def test_vehicle_names_map_to_vehicle(name):
    assert pipeline.map_floodnet_class(name, 99) == 1


def test_unknown_class_is_skipped():
    assert pipeline.map_floodnet_class("tree", 7) is None


# ── convert_visdrone ───────────────────────────────────────────────────

def _make_visdrone(tmp_path, annotation_lines):
    """Build a one-image VisDrone-style split (100 px wide, 200 px high)."""
    split = tmp_path / "raw" / "train"
    (split / "sequences").mkdir(parents=True)
    (split / "annotations").mkdir(parents=True)
    Image.new("RGB", (100, 200)).save(split / "sequences" / "img1.jpg")
    (split / "annotations" / "img1.txt").write_text("\n".join(annotation_lines) + "\n")
    return tmp_path / "raw", tmp_path / "out"


def _labels(out_dir):
    return (out_dir / "labels" / "visdrone_img1.txt").read_text().strip().splitlines()


def test_visdrone_box_is_normalised_to_yolo(tmp_path):
    # x, y, w, h, score, category, truncation, occlusion, pad, pad
    src, out = _make_visdrone(tmp_path, ["10,20,20,40,1,0,0,0,0,0"])
    assert pipeline.convert_visdrone(src, out) == 1
    assert _labels(out) == ["0 0.200000 0.200000 0.200000 0.200000"]


def test_visdrone_ignored_regions_and_unmapped_classes_are_dropped(tmp_path):
    src, out = _make_visdrone(tmp_path, [
        "10,20,20,40,0,0,0,0,0,0",   # score 0 = ignored region
        "10,20,20,40,1,99,0,0,0,0",  # category not in VISDRONE_MAP
        "30,40,10,10,1,3,0,0,0,0",   # car -> vehicle (1)
    ])
    assert pipeline.convert_visdrone(src, out) == 1
    assert [line.split()[0] for line in _labels(out)] == ["1"]


def test_visdrone_zero_area_boxes_are_not_written(tmp_path):
    """A box with no width or height is not a valid YOLO label."""
    src, out = _make_visdrone(tmp_path, [
        "10,20,0,40,1,0,0,0,0,0",   # zero width
        "10,20,20,0,1,0,0,0,0,0",   # zero height
        "50,60,10,10,1,0,0,0,0,0",  # valid
    ])
    assert pipeline.convert_visdrone(src, out) == 1
    assert len(_labels(out)) == 1


# ── merge_dataset ──────────────────────────────────────────────────────

def _make_source(tmp_path, n):
    src = tmp_path / "src"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir(parents=True)
    for i in range(n):
        Image.new("RGB", (8, 8)).save(src / "images" / f"a{i}.jpg")
        (src / "labels" / f"a{i}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    return src


def test_merge_dataset_splits_80_10_10_without_losing_files(tmp_path):
    src = _make_source(tmp_path, 10)
    out = tmp_path / "merged"
    assert pipeline.merge_dataset([src], out) == 10
    counts = {s: len(list((out / s / "images").iterdir())) for s in ("train", "valid", "test")}
    assert counts == {"train": 8, "valid": 1, "test": 1}
    for split, expected in counts.items():
        assert len(list((out / split / "labels").iterdir())) == expected


def test_merge_dataset_is_repeatable(tmp_path):
    src = _make_source(tmp_path, 10)
    out = tmp_path / "merged"
    pipeline.merge_dataset([src], out)
    pipeline.merge_dataset([src], out)  # re-run must not duplicate files
    assert len(list((out / "train" / "images").iterdir())) == 8


def test_merge_dataset_with_no_pairs_returns_zero(tmp_path):
    assert pipeline.merge_dataset([tmp_path / "missing"], tmp_path / "out") == 0


# ── update_data_yaml ───────────────────────────────────────────────────

def test_data_yaml_declares_two_classes(tmp_path):
    path = pipeline.update_data_yaml(tmp_path)
    text = path.read_text()
    assert "nc: 2" in text
    assert "names: ['citizen', 'vehicle']" in text
    assert f"train: {tmp_path}/train/images" in text
