# AI-Based Railway Occupancy Monitoring System using CSRNet

> **Production-grade crowd density estimation, heatmap generation, and occupancy classification for railway environments.**

---

## Overview

This project implements **CSRNet** (Congested Scene Recognition Network) for real-time railway platform crowd monitoring:

| Feature | Details |
|---------|---------|
| Model | CSRNet (VGG16 frontend + dilated convolution backend) |
| Dataset | ShanghaiTech Part A (dense) / Part B (sparse) |
| Output | Density map, crowd count, heatmap overlay, occupancy label |
| Occupancy | LOW / MEDIUM / HIGH classification |
| Platform | Windows VS Code + Google Colab |

---

## Project Structure

```
CSRNET_PROJECT/
├── models/
│   ├── __init__.py
│   └── csrnet_model.py         ← VGG16 + dilated backend
├── utils/
│   ├── __init__.py
│   ├── density_generator.py    ← Adaptive Gaussian density maps
│   ├── preprocessing.py        ← Resize, normalize, augment
│   └── visualization.py        ← Heatmaps, plots, occupancy labels
├── outputs/
│   ├── checkpoints/            ← .pth model files
│   ├── predictions/            ← Result figures
│   └── heatmaps/
├── dataset_loader.py           ← PyTorch Dataset + DataLoader
├── generate_density.py         ← Generate .npy density maps
├── train.py                    ← Full training pipeline
├── predict.py                  ← Inference + visualization
├── sanity_check.py             ← Validate setup
├── test_forward_pass.py        ← Model architecture test
├── colab_training.ipynb        ← Google Colab notebook
├── requirements.txt
├── README.md
└── setup_guide.md
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Download dataset

Download from Kaggle: https://www.kaggle.com/datasets/tthien/shanghaitech

Extract so the structure is:

```
ShanghaiTech/
  part_A/
    train_data/
      images/          ← .jpg images
      ground-truth/    ← GT_IMG_*.mat files
    test_data/
      images/
      ground-truth/
  part_B/
    ...
```

### 3. Generate density maps

```bash
python generate_density.py --dataset_root /path/to/ShanghaiTech --part A
```

Generated density maps (`.npy`) are saved next to each split:

```
ShanghaiTech/part_A/train_data/density_maps/IMG_1.npy ...
```

### 4. Sanity check

```bash
python sanity_check.py --dataset_root /path/to/ShanghaiTech --part A
python test_forward_pass.py
```

### 5. Train

```bash
python train.py --dataset_root /path/to/ShanghaiTech --part A --epochs 50
```

Checkpoints saved to `outputs/checkpoints/`.

### 6. Predict

```bash
python predict.py --image /path/to/crowd_image.jpg
```

Results saved to `outputs/predictions/<name>_result.png`.

---

## Command Reference

| Command | Description |
|---------|-------------|
| `python generate_density.py --dataset_root ./ShanghaiTech --part A` | Generate density maps for Part A |
| `python generate_density.py --dataset_root ./ShanghaiTech --part both` | Both parts |
| `python train.py --dataset_root ./ShanghaiTech --part A --epochs 100` | Train 100 epochs |
| `python train.py --resume outputs/checkpoints/csrnet_epoch_010.pth` | Resume training |
| `python predict.py --image test.jpg` | Predict (auto-loads best checkpoint) |
| `python predict.py --image test.jpg --low_thresh 150 --medium_thresh 400` | Custom thresholds |
| `python sanity_check.py --dataset_root ./ShanghaiTech` | Validate setup |
| `python test_forward_pass.py` | Verify model |

---

## Occupancy Thresholds

| Level | Crowd Count | Color |
|-------|-------------|-------|
| LOW | 0 – 200 | Green |
| MEDIUM | 200 – 500 | Orange |
| HIGH | 500+ | Red |

Adjust via `--low_thresh` / `--medium_thresh` in predict.py.

---

## Outputs

After training and prediction:

```
outputs/
  checkpoints/
    csrnet_best.pth        ← Best validation model
    csrnet_final.pth       ← Final epoch model
    csrnet_epoch_XXX.pth   ← Per-epoch checkpoints
  predictions/
    <name>_result.png      ← 3-panel result figure
  training_loss.png        ← Loss curve
```

---

## Google Colab

Open `colab_training.ipynb` in Colab. It will:

1. Install dependencies
2. Download ShanghaiTech via Kaggle API
3. Generate density maps
4. Train CSRNet on GPU
5. Run prediction and display results

---

## Architecture

```
Input Image [3, H, W]
     │
     ▼
VGG16 Frontend (conv1–pool3)
     │  (stride 8 → spatial size H/8 × W/8)
     ▼
Dilated Backend (dilation=2, 4 conv layers)
     │
     ▼
Output Conv 1×1
     │
     ▼
Density Map [1, H/8, W/8]
     │
     ▼
sum() → Crowd Count → Occupancy Label
```
