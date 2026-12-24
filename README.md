# AquaGuard Drone CV

**Finds people and vehicles in drone footage of floods.** Give it an aerial photo or video; it returns the same footage with boxes drawn, a count for each class, and a confidence for each detection. It is the computer-vision part of the AquaGuard flood-rescue project.

[![CI](https://github.com/minhquan-maker/flood-rescue-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/minhquan-maker/flood-rescue-cv/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![YOLOv11](https://img.shields.io/badge/YOLOv11-Ultralytics-0B23A9?style=flat-square)
![Gradio](https://img.shields.io/badge/Gradio-F97316?style=flat-square&logo=gradio&logoColor=white)

<p align="center">
  <img src="docs/readme-demo.jpg" alt="Aerial flood photo: two people detected on a floating roof" width="520">
</p>
<p align="center"><sub>Two people found on a floating roof, confidence 0.80 and 0.67. "civilian" is the upstream name of the <b>citizen</b> class. Photo: @ANI_news, as credited on the image.</sub></p>

## State of the project

| Part | State |
|---|---|
| Detecting **citizens** and **vehicles** | Trained and evaluated |
| Detecting **rescuers** | Not trained: no suitable dataset yet, so the count is always 0 |
| App for photos and videos (Gradio) | In `app/`; needs a trained weights file |
| Training pipeline | In `training/`; 16 unit tests run on every push |
| Trained weights | Not in this repository |
| Demo on [Hugging Face](https://huggingface.co/spaces/minhquan2512/aquaguard-drone-cv) | Offline: it stopped with a runtime error (checked 24/12/2026) |

## Results

Four sizes of YOLOv11, trained for 50 epochs at 640 px on VisDrone and FloodNet together:

| Model | Precision | Recall | mAP<sub>50</sub> | mAP<sub>50–95</sub> | Training time |
|---|---|---|---|---|---|
| nano | 85.2% | 77.3% | 85.3% | 49.6% | ~43 min |
| **small** | 87.0% | **78.8%** | **86.9%** | **52.3%** | ~47 min |
| medium | 87.4% | 77.3% | 86.2% | 51.7% | ~84 min |
| large | **88.5%** | 77.9% | 86.1% | 51.7% | ~109 min |

**The small model is the one to use:** best recall and mAP, at about half the training time of the larger two.

**Read these numbers with care:**

- Recall of 77–79% means that more than one in five objects is missed. For rescue work that is not good enough on its own.
- The images were split at random, so similar scenes can appear in both training and validation. Results on a new flood may be lower.
- Weak spots: cars seen from directly above, people partly hidden, and very small objects.

Details in [docs/6-evaluation.md](docs/6-evaluation.md).

## How it works

```mermaid
flowchart LR
    V["VisDrone 2019"] --> C["Convert to<br/>2 classes"]
    F["FloodNet"] --> C
    C --> S["Merge and split<br/>80 / 10 / 10"]
    S --> T["Train<br/>YOLOv11"]
    T --> W["best.pt"]
    W --> A["App"]
    P["Photo or video"] --> A
    A --> R["Boxes + count"]
```

| Class | Comes from |
|---|---|
| **citizen** | pedestrians, people, bicycles, people in the water |
| **vehicle** | cars, vans, buses, trucks, tricycles, boats |

## Run it

```bash
git clone https://github.com/minhquan-maker/flood-rescue-cv.git
cd flood-rescue-cv
python3 -m venv venv && source venv/bin/activate
pip install -r app/requirements.txt
```

**1. Train a model.** This downloads both datasets (FloodNet needs the Kaggle CLI) and copies the best weights to `app/weights/`. Use a GPU, or [training/colab_train.ipynb](training/colab_train.ipynb) on Colab.

```bash
python training/pipeline.py --model yolo11s --epochs 50 --imgsz 640
mv app/weights/yolo11s.pt app/weights/yolov11s.pt
```

The rename is needed because Ultralytics calls the file `yolo11s.pt` and the app looks for `yolov11s.pt`.

**2. Start the app** at `http://localhost:7860`. If you already have weights, put them in `app/weights/yolov11s.pt` (or `n`, `m`, `l`) and skip step 1.

```bash
python app/app.py
```

**Tests:** `pip install pytest pillow`, then `pytest`.

## Folders

| Folder | Content |
|---|---|
| `app/` | The Gradio app and its styles |
| `training/` | Download, convert, merge and train; Colab notebook |
| `tests/` | Tests of the data pipeline |
| `docs/` | [Overview](docs/1-explain.md) · [Pipeline](docs/2-pipeline.md) · [Model](docs/3-model.md) · [Training](docs/4-training.md) · [Dataset](docs/5-dataset.md) · [Evaluation](docs/6-evaluation.md) · [Deployment](docs/7-deployment.md) · [Known issues](docs/8-troubleshooting.md) |

## Credits

- **Data:** [VisDrone 2019](https://github.com/VisDrone/VisDrone-Dataset) and [FloodNet](https://www.kaggle.com/datasets/kushalbhattarai/floodnet) (Hurricane Harvey).
- **Model:** [YOLOv11](https://docs.ultralytics.com) by Ultralytics, released under AGPL-3.0.
- **Starting point:** *Urban Disaster Monitor* by Carolina Soares, a six-class detector. This project reduces it to two flood-rescue classes and trains again.

Built by [Nguyen Minh Quan](https://github.com/minhquan-maker).
