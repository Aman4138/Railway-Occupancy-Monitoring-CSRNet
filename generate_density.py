"""
generate_density.py

Generate Gaussian density maps from ShanghaiTech .mat annotations.

USAGE (from the CSRNET_PROJECT folder):
  python generate_density.py --dataset_root /path/to/ShanghaiTech --part A
  python generate_density.py --dataset_root /path/to/ShanghaiTech --part B

The script will:
  1. Locate the correct images and annotation folders.
  2. Generate .npy density maps for both train and test splits.
  3. Save them next to the images OR in a custom output folder.

ShanghaiTech expected layout:
  ShanghaiTech/
    part_A/
      train_data/
        images/      ← .jpg images
        ground-truth/  ← GT_IMG_*.mat files
      test_data/
        images/
        ground-truth/
    part_B/
      train_data/ ...
      test_data/ ...
"""

import argparse
import os
import sys

# Ensure project root is on Python path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from utils.density_generator import generate_and_save


# -----------------------------------------------------------------------
def find_dataset_root(candidate: str) -> str:
    """
    Resolve the dataset root directory.
    Accepts:
      - Absolute path
      - Path relative to CWD
      - Path relative to this script
    """
    for base in [None, SCRIPT_DIR, os.getcwd()]:
        path = candidate if base is None else os.path.join(base, candidate)
        path = os.path.normpath(os.path.abspath(path))
        if os.path.isdir(path):
            return path

    raise FileNotFoundError(
        f"\n[ERROR] Dataset root not found: '{candidate}'\n"
        "Please provide the correct path to the ShanghaiTech folder.\n"
        "Example:\n"
        "  python generate_density.py --dataset_root /data/ShanghaiTech --part A\n"
        "  python generate_density.py --dataset_root ./ShanghaiTech        --part A\n"
    )


def resolve_split_paths(dataset_root: str, part: str, split: str) -> tuple:
    """
    Return (images_dir, annotations_dir, output_dir) for a given part/split.

    Tries multiple known folder name variants for annotations.
    """
    part_dir  = os.path.join(dataset_root, f"part_{part}", f"{split}_data")
    img_dir   = os.path.join(part_dir, "images")
    out_dir   = os.path.join(part_dir, "density_maps")

    # annotation folder can be named differently across downloads
    ann_candidates = ["ground-truth", "ground_truth", "GT", "annotations"]
    ann_dir = None
    for candidate in ann_candidates:
        p = os.path.join(part_dir, candidate)
        if os.path.isdir(p):
            ann_dir = p
            break

    return img_dir, ann_dir, out_dir


# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate ShanghaiTech density maps for CSRNet."
    )
    parser.add_argument(
        '--dataset_root',
        type=str,
        default='ShanghaiTech',
        help='Path to the ShanghaiTech root directory (default: ./ShanghaiTech)',
    )
    parser.add_argument(
        '--part',
        type=str,
        choices=['A', 'B', 'both'],
        default='A',
        help="Dataset part: A (dense), B (sparse), or both (default: A)",
    )
    parser.add_argument(
        '--fixed_sigma',
        type=float,
        default=15.0,
        help='Fixed Gaussian sigma when adaptive=False (default: 15)',
    )
    parser.add_argument(
        '--no_adaptive',
        action='store_true',
        help='Disable adaptive sigma; use fixed_sigma for all images',
    )
    parser.add_argument(
        '--k_nearest',
        type=int,
        default=3,
        help='Neighbors for adaptive sigma (default: 3)',
    )
    args = parser.parse_args()

    # ---- Resolve dataset root ----
    try:
        dataset_root = find_dataset_root(args.dataset_root)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    print(f"\n[generate_density] Dataset root  : {dataset_root}")
    print(f"[generate_density] Part(s)        : {args.part}")
    print(f"[generate_density] Adaptive sigma : {not args.no_adaptive}\n")

    parts  = ['A', 'B'] if args.part == 'both' else [args.part]
    splits = ['train', 'test']

    total_generated = 0

    for part in parts:
        for split in splits:
            img_dir, ann_dir, out_dir = resolve_split_paths(dataset_root, part, split)

            print(f"{'─'*60}")
            print(f"[Part {part} | {split:5s}]")
            print(f"  Images       : {img_dir}")
            print(f"  Annotations  : {ann_dir}")
            print(f"  Output       : {out_dir}")

            if not os.path.isdir(img_dir):
                print(f"  [SKIP] Images directory not found: {img_dir}")
                continue

            if ann_dir is None or not os.path.isdir(ann_dir):
                print(f"  [SKIP] Annotations directory not found (tried: "
                      f"ground-truth, ground_truth, GT, annotations)")
                continue

            try:
                n = generate_and_save(
                    images_dir=img_dir,
                    annotations_dir=ann_dir,
                    output_dir=out_dir,
                    adaptive=not args.no_adaptive,
                    fixed_sigma=args.fixed_sigma,
                    k_nearest=args.k_nearest,
                    verbose=True,
                )
                total_generated += n
            except Exception as e:
                print(f"  [ERROR] {e}")

    print(f"\n{'='*60}")
    print(f"[generate_density] Total density maps generated: {total_generated}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()
