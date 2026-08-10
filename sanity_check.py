"""
sanity_check.py

Validates the project environment:
  1. Python imports
  2. Project structure (folders exist)
  3. Dataset folder structure
  4. Density map presence
  5. DataLoader (loads 1 batch)

USAGE:
  python sanity_check.py --dataset_root /path/to/ShanghaiTech --part A
"""

import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

PASS  = "  [PASS]"
FAIL  = "  [FAIL]"
WARN  = "  [WARN]"
SKIP  = "  [SKIP]"


# -----------------------------------------------------------------------
def check_imports():
    print("\n--- 1. Checking imports ---")
    required = [
        ('torch',        'torch'),
        ('torchvision',  'torchvision'),
        ('cv2',          'opencv-python'),
        ('numpy',        'numpy'),
        ('scipy',        'scipy'),
        ('matplotlib',   'matplotlib'),
        ('tqdm',         'tqdm'),
        ('PIL',          'pillow'),
        ('h5py',         'h5py'),
    ]
    all_ok = True
    for module, pkg in required:
        try:
            __import__(module)
            print(f"{PASS} {pkg}")
        except ImportError:
            print(f"{FAIL} {pkg}  →  pip install {pkg}")
            all_ok = False
    return all_ok


def check_project_structure():
    print("\n--- 2. Checking project structure ---")
    required_dirs  = ['models', 'utils', 'outputs/checkpoints', 'outputs/predictions', 'outputs/heatmaps']
    required_files = [
        'models/csrnet_model.py',
        'models/__init__.py',
        'utils/density_generator.py',
        'utils/preprocessing.py',
        'utils/visualization.py',
        'utils/__init__.py',
        'dataset_loader.py',
        'generate_density.py',
        'train.py',
        'predict.py',
        'requirements.txt',
    ]
    all_ok = True
    for d in required_dirs:
        p = os.path.join(SCRIPT_DIR, d)
        if os.path.isdir(p):
            print(f"{PASS} dir : {d}")
        else:
            os.makedirs(p, exist_ok=True)
            print(f"{WARN} dir created: {d}")

    for f in required_files:
        p = os.path.join(SCRIPT_DIR, f)
        if os.path.isfile(p):
            print(f"{PASS} file: {f}")
        else:
            print(f"{FAIL} file: {f}")
            all_ok = False
    return all_ok


def check_dataset(dataset_root: str, part: str):
    print(f"\n--- 3. Checking dataset: Part {part} ---")
    dataset_root = os.path.normpath(os.path.abspath(dataset_root))

    if not os.path.isdir(dataset_root):
        print(f"{FAIL} Dataset root not found: {dataset_root}")
        return False

    print(f"{PASS} Dataset root: {dataset_root}")
    all_ok = True

    for split in ['train', 'test']:
        base     = os.path.join(dataset_root, f'part_{part}', f'{split}_data')
        img_dir  = os.path.join(base, 'images')
        dm_dir   = os.path.join(base, 'density_maps')

        if os.path.isdir(img_dir):
            n = len([f for f in os.listdir(img_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))])
            print(f"{PASS} {split}/images     : {n} images found")
        else:
            print(f"{FAIL} {split}/images     : NOT FOUND ({img_dir})")
            all_ok = False

        if os.path.isdir(dm_dir):
            n = len([f for f in os.listdir(dm_dir) if f.endswith('.npy')])
            if n > 0:
                print(f"{PASS} {split}/density_maps: {n} .npy files found")
            else:
                print(f"{WARN} {split}/density_maps: folder exists but NO .npy files — run generate_density.py first")
        else:
            print(f"{WARN} {split}/density_maps: NOT FOUND — run generate_density.py first")

    return all_ok


def check_dataloader(dataset_root: str, part: str):
    print(f"\n--- 4. Checking DataLoader ---")
    from dataset_loader import ShanghaiTechDataset

    img_dir = os.path.join(dataset_root, f'part_{part}', 'train_data', 'images')
    dm_dir  = os.path.join(dataset_root, f'part_{part}', 'train_data', 'density_maps')

    if not os.path.isdir(img_dir) or not os.path.isdir(dm_dir):
        print(f"{SKIP} DataLoader check — dataset not ready.")
        return True

    npy_files = [f for f in os.listdir(dm_dir) if f.endswith('.npy')]
    if not npy_files:
        print(f"{SKIP} DataLoader check — no density maps yet.")
        return True

    try:
        ds = ShanghaiTechDataset(img_dir, dm_dir, augment=False, max_size=256)
        img, dm = ds[0]
        print(f"{PASS} Image tensor shape  : {img.shape}")
        print(f"{PASS} Density tensor shape: {dm.shape}")
        assert img.ndim == 3 and img.shape[0] == 3,  f"Bad image shape: {img.shape}"
        assert dm.ndim  == 3 and dm.shape[0]  == 1,  f"Bad density shape: {dm.shape}"
        # density should be image / 8
        expected_H = img.shape[1] // 8
        expected_W = img.shape[2] // 8
        assert dm.shape[1] == expected_H and dm.shape[2] == expected_W, (
            f"Density shape mismatch: got {dm.shape}, expected [1,{expected_H},{expected_W}]"
        )
        print(f"{PASS} Tensor dimension alignment verified.")
        return True
    except Exception as e:
        print(f"{FAIL} DataLoader error: {e}")
        return False


# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_root', type=str, default='ShanghaiTech')
    parser.add_argument('--part',         type=str, default='A', choices=['A','B'])
    args = parser.parse_args()

    results = []
    results.append(check_imports())
    results.append(check_project_structure())
    dataset_root = os.path.normpath(os.path.abspath(args.dataset_root))
    results.append(check_dataset(dataset_root, args.part))
    results.append(check_dataloader(dataset_root, args.part))

    print(f"\n{'='*50}")
    if all(results):
        print("  ALL CHECKS PASSED — project is ready.")
    else:
        print("  SOME CHECKS FAILED — review messages above.")
    print(f"{'='*50}\n")


if __name__ == '__main__':
    main()
