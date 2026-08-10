"""
predict.py

Inference pipeline for CSRNet crowd density estimation.

USAGE:
  python predict.py --image path/to/image.jpg --checkpoint outputs/checkpoints/csrnet_best.pth
  python predict.py --image path/to/image.jpg  # uses latest checkpoint automatically

Outputs (saved to outputs/predictions/):
  - <stem>_result.png   : 3-panel figure (original | density map | heatmap overlay)
  - Console             : crowd count + occupancy label
"""

import argparse
import os
import sys
import glob

import cv2
import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models.csrnet_model import CSRNet
from utils.preprocessing import preprocess_image_for_inference
from utils.visualization import (
    classify_occupancy,
    save_prediction_figure,
    THRESHOLDS,
)


# -----------------------------------------------------------------------
def find_latest_checkpoint(ckpt_dir: str) -> str | None:
    """Return the most recently modified .pth checkpoint in ckpt_dir."""
    pth_files = glob.glob(os.path.join(ckpt_dir, '*.pth'))
    if not pth_files:
        return None
    return max(pth_files, key=os.path.getmtime)


def load_model(checkpoint_path: str, device: torch.device) -> CSRNet:
    """Load CSRNet from a .pth file (state_dict or full checkpoint)."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"[predict] Checkpoint not found: {checkpoint_path}")

    model = CSRNet(load_weights=False).to(device)
    ckpt  = torch.load(checkpoint_path, map_location=device)

    # Handle full checkpoint dict vs bare state dict
    if isinstance(ckpt, dict) and 'model_state' in ckpt:
        state = ckpt['model_state']
    else:
        state = ckpt

    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"[predict] Model loaded from: {checkpoint_path}")
    return model


# -----------------------------------------------------------------------
@torch.no_grad()
def predict_single(
    image_path: str,
    model: CSRNet,
    device: torch.device,
    max_size: int = 1024,
    thresholds: dict = None,
    save_dir: str = None,
):
    """
    Run inference on a single image.

    Returns:
        count      : float  — estimated crowd count
        occupancy  : str    — 'LOW' | 'MEDIUM' | 'HIGH'
        density_np : np.ndarray [H, W]
    """
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise IOError(f"[predict] Cannot read image: {image_path}")

    # ---- Preprocess ----
    img_tensor, orig_H, orig_W = preprocess_image_for_inference(img_bgr, max_size=max_size)
    img_tensor = img_tensor.to(device)

    # ---- Forward pass ----
    density_tensor = model(img_tensor)                   # [1, 1, H/8, W/8]
    density_np     = density_tensor.squeeze().cpu().numpy()  # [H/8, W/8]

    # ---- Crowd count: sum over the density map ----
    # CSRNet density map sums to count (after count-preserving density resize)
    # Scale factor: density was generated on full-res image, then resized /8
    # The sum of the 1/8-res density already equals the count.
    count = float(density_np.sum())

    occupancy = classify_occupancy(count, thresholds)

    # ---- Save result ----
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        stem      = os.path.splitext(os.path.basename(image_path))[0]
        save_path = os.path.join(save_dir, f"{stem}_result.png")
        save_prediction_figure(
            img_bgr=img_bgr,
            density=density_np,
            count=count,
            save_path=save_path,
            thresholds=thresholds,
        )

    return count, occupancy, density_np


# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='CSRNet inference.')
    parser.add_argument('--image',      type=str, required=True,
                        help='Path to input image.')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Path to .pth checkpoint (auto-detected if omitted).')
    parser.add_argument('--max_size',   type=int, default=1024,
                        help='Max image dimension for inference (default: 1024).')
    parser.add_argument('--low_thresh',    type=float, default=200,
                        help='Low→Medium occupancy threshold (default: 200).')
    parser.add_argument('--medium_thresh', type=float, default=500,
                        help='Medium→High occupancy threshold (default: 500).')
    parser.add_argument('--save_dir',   type=str,
                        default=os.path.join(SCRIPT_DIR, 'outputs', 'predictions'),
                        help='Directory to save prediction figures.')
    args = parser.parse_args()

    # ---- Device ----
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[predict] Device: {device}")

    # ---- Checkpoint ----
    ckpt_dir = os.path.join(SCRIPT_DIR, 'outputs', 'checkpoints')
    if args.checkpoint:
        ckpt_path = args.checkpoint
    else:
        ckpt_path = os.path.join(ckpt_dir, 'csrnet_best.pth')
        if not os.path.isfile(ckpt_path):
            ckpt_path = find_latest_checkpoint(ckpt_dir)
        if ckpt_path is None:
            print(
                "[ERROR] No checkpoint found in outputs/checkpoints/.\n"
                "        Train the model first:\n"
                "        python train.py --dataset_root /path/to/ShanghaiTech --part A"
            )
            sys.exit(1)

    # ---- Thresholds ----
    thresholds = {
        'LOW':    (0,                args.low_thresh),
        'MEDIUM': (args.low_thresh,  args.medium_thresh),
        'HIGH':   (args.medium_thresh, float('inf')),
    }

    # ---- Load model ----
    model = load_model(ckpt_path, device)

    # ---- Predict ----
    image_path = os.path.normpath(os.path.abspath(args.image))
    count, occupancy, density = predict_single(
        image_path=image_path,
        model=model,
        device=device,
        max_size=args.max_size,
        thresholds=thresholds,
        save_dir=args.save_dir,
    )

    print(f"\n{'='*50}")
    print(f"  Image      : {os.path.basename(image_path)}")
    print(f"  Count      : {count:.1f} people")
    print(f"  Occupancy  : {occupancy}")
    print(f"  Result     : {args.save_dir}")
    print(f"{'='*50}\n")


if __name__ == '__main__':
    main()
