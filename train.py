"""
train.py

Full CSRNet training pipeline for ShanghaiTech crowd counting.

USAGE:
  python train.py --dataset_root /path/to/ShanghaiTech --part A

Key features:
  - Adam optimizer + StepLR scheduler
  - Gradient clipping (prevents NaN/exploding gradients)
  - Checkpoint saving (every epoch + best model)
  - Resume training support
  - GPU / CPU auto-detection
  - tqdm progress bars
  - Training loss plot saved at end
"""

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import StepLR
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from models.csrnet_model import CSRNet
from dataset_loader import build_dataloaders
from utils.visualization import plot_training_losses


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------
def resolve_split_dirs(dataset_root: str, part: str, split: str) -> tuple:
    """Return (images_dir, density_dir) for a dataset split."""
    base = os.path.join(dataset_root, f"part_{part}", f"{split}_data")

    images_dir = os.path.join(base, "images")

    # density_maps can be inside the data split dir
    density_dir = os.path.join(base, "density_maps")

    return images_dir, density_dir


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# -----------------------------------------------------------------------
# Training / Validation loops
# -----------------------------------------------------------------------
def train_one_epoch(model, loader, criterion, optimizer, device, max_grad_norm=1.0):
    model.train()
    epoch_loss = 0.0
    n_batches  = 0

    pbar = tqdm(loader, desc='  Train', leave=False, unit='batch')
    for imgs, densities in pbar:
        # Handle both tensor and list-of-tensor batches
        if isinstance(imgs, list):
            imgs      = imgs[0].unsqueeze(0)
            densities = densities[0].unsqueeze(0)

        imgs      = imgs.to(device, non_blocking=True)
        densities = densities.to(device, non_blocking=True)

        optimizer.zero_grad()
        preds = model(imgs)

        # Shape guard: preds [B,1,H,W], densities [B,1,H,W]
        if preds.shape != densities.shape:
            densities = torch.nn.functional.interpolate(
                densities, size=preds.shape[2:], mode='bilinear', align_corners=False
            )

        loss = criterion(preds, densities)

        # NaN guard
        if torch.isnan(loss):
            print("\n[WARN] NaN loss detected, skipping batch.")
            continue

        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        optimizer.step()

        epoch_loss += loss.item()
        n_batches  += 1
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    return epoch_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    epoch_loss = 0.0
    n_batches  = 0

    for imgs, densities in loader:
        if isinstance(imgs, list):
            imgs      = imgs[0].unsqueeze(0)
            densities = densities[0].unsqueeze(0)

        imgs      = imgs.to(device, non_blocking=True)
        densities = densities.to(device, non_blocking=True)

        preds = model(imgs)

        if preds.shape != densities.shape:
            densities = torch.nn.functional.interpolate(
                densities, size=preds.shape[2:], mode='bilinear', align_corners=False
            )

        loss = criterion(preds, densities)
        if not torch.isnan(loss):
            epoch_loss += loss.item()
            n_batches  += 1

    return epoch_loss / max(n_batches, 1)


# -----------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description='Train CSRNet on ShanghaiTech.')
    parser.add_argument('--dataset_root', type=str, default='ShanghaiTech',
                        help='Path to ShanghaiTech root (default: ./ShanghaiTech)')
    parser.add_argument('--part',         type=str, default='A', choices=['A', 'B'],
                        help='Dataset part: A or B (default: A)')
    parser.add_argument('--epochs',       type=int, default=50)
    parser.add_argument('--lr',           type=float, default=1e-5)
    parser.add_argument('--max_size',     type=int, default=512,
                        help='Max image dimension (default: 512)')
    parser.add_argument('--val_fraction', type=float, default=0.1)
    parser.add_argument('--resume',       type=str, default=None,
                        help='Path to checkpoint .pth to resume from')
    parser.add_argument('--workers',      type=int, default=0)
    parser.add_argument('--no_pretrain',  action='store_true',
                        help='Skip VGG16 pretrained weights')
    args = parser.parse_args()

    # ---- Paths ----
    dataset_root = os.path.normpath(os.path.abspath(args.dataset_root))
    ckpt_dir     = os.path.join(SCRIPT_DIR, 'outputs', 'checkpoints')
    loss_plot    = os.path.join(SCRIPT_DIR, 'outputs', 'training_loss.png')
    os.makedirs(ckpt_dir, exist_ok=True)

    images_dir, density_dir = resolve_split_dirs(dataset_root, args.part, 'train')

    print(f"\n{'='*60}")
    print(f"  CSRNet Training Pipeline")
    print(f"{'='*60}")
    print(f"  Dataset root : {dataset_root}")
    print(f"  Part         : {args.part}")
    print(f"  Images       : {images_dir}")
    print(f"  Density maps : {density_dir}")
    print(f"  Epochs       : {args.epochs}")
    print(f"  LR           : {args.lr}")
    print(f"  Checkpoint   : {ckpt_dir}")
    print(f"{'='*60}\n")

    # ---- Device ----
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[Train] Device: {device}")
    if device.type == 'cuda':
        print(f"[Train] GPU   : {torch.cuda.get_device_name(0)}")

    # ---- DataLoaders ----
    train_loader, val_loader = build_dataloaders(
        images_dir=images_dir,
        density_dir=density_dir,
        batch_size=1,
        val_fraction=args.val_fraction,
        num_workers=args.workers,
        max_size=args.max_size,
    )

    # ---- Model ----
    model = CSRNet(load_weights=not args.no_pretrain).to(device)
    print(f"[Train] Model parameters: {count_parameters(model):,}")

    # ---- Optimizer & Scheduler ----
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=20, gamma=0.5)
    criterion = nn.MSELoss()

    # ---- Resume ----
    start_epoch = 1
    best_val    = float('inf')
    train_losses, val_losses = [], []

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        optimizer.load_state_dict(ckpt['optimizer_state'])
        start_epoch  = ckpt.get('epoch', 0) + 1
        best_val     = ckpt.get('best_val', float('inf'))
        train_losses = ckpt.get('train_losses', [])
        val_losses   = ckpt.get('val_losses', [])
        print(f"[Train] Resumed from epoch {start_epoch - 1}: {args.resume}")

    # ---- Training loop ----
    t0 = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.time()

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss   = validate(model, val_loader, criterion, device)
        scheduler.step()

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        elapsed = time.time() - t_ep
        eta     = elapsed * (args.epochs - epoch)

        print(
            f"[Epoch {epoch:3d}/{args.epochs}] "
            f"Train Loss: {train_loss:.6f}  "
            f"Val Loss: {val_loss:.6f}  "
            f"LR: {scheduler.get_last_lr()[0]:.2e}  "
            f"Time: {elapsed:.1f}s  "
            f"ETA: {eta/60:.1f}m"
        )

        # ---- Checkpoint (every epoch) ----
        ckpt_path = os.path.join(ckpt_dir, f'csrnet_epoch_{epoch:03d}.pth')
        torch.save({
            'epoch':           epoch,
            'model_state':     model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'train_loss':      train_loss,
            'val_loss':        val_loss,
            'best_val':        best_val,
            'train_losses':    train_losses,
            'val_losses':      val_losses,
        }, ckpt_path)

        # ---- Best model ----
        if val_loss < best_val:
            best_val = val_loss
            best_path = os.path.join(ckpt_dir, 'csrnet_best.pth')
            torch.save(model.state_dict(), best_path)
            print(f"  ★ New best model saved (val_loss={best_val:.6f}): {best_path}")

    # ---- Final model ----
    final_path = os.path.join(ckpt_dir, 'csrnet_final.pth')
    torch.save(model.state_dict(), final_path)
    print(f"\n[Train] Final model saved: {final_path}")
    print(f"[Train] Total time: {(time.time()-t0)/60:.1f} minutes")

    # ---- Loss plot ----
    plot_training_losses(train_losses, val_losses, loss_plot)
    print(f"[Train] Loss plot: {loss_plot}")


if __name__ == '__main__':
    main()
