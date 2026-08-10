# Setup Guide — CSRNet Railway Occupancy Monitor

---

## Requirements

| Requirement | Version |
|-------------|---------|
| Python | 3.9 – 3.11 |
| PyTorch | ≥ 2.0 |
| CUDA (optional) | 11.8 / 12.x |
| RAM | ≥ 8 GB |
| Disk | ≥ 5 GB (dataset + checkpoints) |

---

## Windows VS Code Setup

### 1. Install Python

Download from https://python.org/downloads — check "Add to PATH" during install.

```powershell
python --version    # should print 3.9+
```

### 2. Create virtual environment

```powershell
cd CSRNET_PROJECT
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

For GPU (CUDA 12.x):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

### 4. Open in VS Code

```powershell
code .
```

- Select interpreter: `Ctrl+Shift+P` → "Python: Select Interpreter" → choose `venv`

---

## Dataset Setup

1. Download from Kaggle: https://www.kaggle.com/datasets/tthien/shanghaitech
2. Extract the ZIP to a folder, e.g. `C:\Data\ShanghaiTech`

Expected structure:

```
ShanghaiTech\
  part_A\
    train_data\
      images\       ← IMG_1.jpg, IMG_2.jpg …
      ground-truth\ ← GT_IMG_1.mat, GT_IMG_2.mat …
    test_data\
      images\
      ground-truth\
  part_B\
    ...
```

### 5. Generate density maps

```powershell
python generate_density.py --dataset_root C:\Data\ShanghaiTech --part A
```

If your annotation folder is named differently (e.g. `ground_truth`), the script auto-detects it.

---

## Execution Order

```
1.  pip install -r requirements.txt
2.  python test_forward_pass.py                         # verify model
3.  python generate_density.py --dataset_root ...       # generate .npy files
4.  python sanity_check.py --dataset_root ...           # validate everything
5.  python train.py --dataset_root ... --epochs 50      # train
6.  python predict.py --image /path/to/image.jpg        # inference
```

---

## Debugging Guide

### ModuleNotFoundError

```
ModuleNotFoundError: No module named 'torch'
```

**Fix:** activate venv and install requirements:

```powershell
venv\Scripts\activate
pip install -r requirements.txt
```

---

### FileNotFoundError — images

```
[ERROR] Images folder not found: ../ShanghaiTech/part_A/train_data/images
```

**Fix:** pass the correct absolute path:

```powershell
python generate_density.py --dataset_root C:\Data\ShanghaiTech --part A
```

The `--dataset_root` should point to the folder that **contains** `part_A` and `part_B`.

---

### FileNotFoundError — density maps

```
RuntimeError: No valid image+density pairs found.
```

**Fix:** run generate_density.py **before** training:

```powershell
python generate_density.py --dataset_root C:\Data\ShanghaiTech --part A
```

---

### CUDA out of memory

**Fix:** reduce image size:

```powershell
python train.py --max_size 256 ...
```

---

### NaN loss during training

Usually caused by very large density values or bad normalization.

**Fix:** verify density maps were generated correctly:

```python
import numpy as np
dm = np.load('path/to/IMG_1.npy')
print(dm.sum(), dm.max())   # sum should ≈ head count; max should be small float
```

---

### Checkpoint not found in predict.py

```
[ERROR] No checkpoint found in outputs/checkpoints/
```

**Fix:** train first or specify checkpoint path:

```powershell
python train.py --dataset_root ... --epochs 10
python predict.py --image test.jpg --checkpoint outputs/checkpoints/csrnet_best.pth
```

---

### Tensor shape mismatch

The model reduces spatial size by 8×. Input must be divisible by 8.

The dataset loader handles this automatically via `make_multiple_of_8()`. If you see shape errors, check that `utils/preprocessing.py` is loaded correctly.

---

### Windows matplotlib backend error

```
cannot connect to X server
```

**Fix:** Already handled — `visualization.py` uses `matplotlib.use('Agg')` at the top.

---

## Google Colab Tips

- Set runtime to GPU: **Runtime → Change runtime type → GPU**
- Upload `kaggle.json` from your Kaggle account settings
- The notebook (`colab_training.ipynb`) handles the entire pipeline end-to-end

---

## Common Commands Cheatsheet

```bash
# Generate density maps
python generate_density.py --dataset_root ./ShanghaiTech --part A

# Generate for both parts
python generate_density.py --dataset_root ./ShanghaiTech --part both

# Validate project
python sanity_check.py --dataset_root ./ShanghaiTech --part A

# Test model
python test_forward_pass.py

# Train (50 epochs)
python train.py --dataset_root ./ShanghaiTech --part A --epochs 50

# Train Part B
python train.py --dataset_root ./ShanghaiTech --part B --epochs 50

# Resume training
python train.py --dataset_root ./ShanghaiTech --resume outputs/checkpoints/csrnet_epoch_010.pth

# Predict (auto-load best checkpoint)
python predict.py --image path/to/image.jpg

# Predict with custom thresholds
python predict.py --image path/to/image.jpg --low_thresh 150 --medium_thresh 400
```
