"""
utils/visualization.py

Heatmap overlay, density map plots, occupancy labels, training loss plots.
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')          # non-interactive backend — safe for VS Code + Colab
import matplotlib.pyplot as plt
import os


# -----------------------------------------------------------------------
# Occupancy classification
# -----------------------------------------------------------------------
THRESHOLDS = {
    'LOW':    (0,   200),
    'MEDIUM': (200, 500),
    'HIGH':   (500, float('inf')),
}

OCCUPANCY_COLORS = {
    'LOW':    (0,   200, 0),    # Green (BGR)
    'MEDIUM': (0,   165, 255),  # Orange
    'HIGH':   (0,   0,   255),  # Red
}


def classify_occupancy(count: float, thresholds: dict = None) -> str:
    """Classify crowd count into LOW / MEDIUM / HIGH."""
    th = thresholds or THRESHOLDS
    for label, (lo, hi) in th.items():
        if lo <= count < hi:
            return label
    return 'HIGH'


# -----------------------------------------------------------------------
# Heatmap overlay
# -----------------------------------------------------------------------
def density_to_heatmap(density: np.ndarray) -> np.ndarray:
    """
    Convert a 2-D density map [H, W] to a JET colormap BGR image [H, W, 3].
    """
    d = density.copy().astype(np.float32)
    d_max = d.max()
    if d_max > 0:
        d /= d_max
    d_uint8  = (d * 255).astype(np.uint8)
    heatmap  = cv2.applyColorMap(d_uint8, cv2.COLORMAP_JET)
    return heatmap   # BGR


def overlay_heatmap(
    img_bgr: np.ndarray,
    density: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Blend a JET heatmap over the original BGR image.

    Args:
        img_bgr : Original image [H, W, 3] BGR.
        density : Density map [Hd, Wd] (may differ from img size).
        alpha   : Blend weight for heatmap (0 = only image, 1 = only heatmap).

    Returns:
        overlay : Blended image [H, W, 3] BGR.
    """
    H, W = img_bgr.shape[:2]
    heatmap_orig = density_to_heatmap(density)
    heatmap_resized = cv2.resize(heatmap_orig, (W, H), interpolation=cv2.INTER_LINEAR)
    overlay = cv2.addWeighted(img_bgr, 1 - alpha, heatmap_resized, alpha, 0)
    return overlay


# -----------------------------------------------------------------------
# Prediction figure
# -----------------------------------------------------------------------
def save_prediction_figure(
    img_bgr: np.ndarray,
    density: np.ndarray,
    count: float,
    save_path: str,
    thresholds: dict = None,
):
    """
    Save a 3-panel figure: Original | Density Map | Heatmap Overlay.

    Panel titles include crowd count and occupancy label.
    """
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    occupancy = classify_occupancy(count, thresholds)
    H, W      = img_bgr.shape[:2]

    img_rgb     = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    heatmap_rgb = cv2.cvtColor(
        overlay_heatmap(img_bgr, density, alpha=0.55),
        cv2.COLOR_BGR2RGB,
    )

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # --- Panel 1: Original ---
    axes[0].imshow(img_rgb)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # --- Panel 2: Density Map ---
    dm_up = cv2.resize(density, (W, H), interpolation=cv2.INTER_LINEAR)
    im = axes[1].imshow(dm_up, cmap='jet')
    axes[1].set_title(
        f'Density Map\nEstimated Count: {count:.1f}',
        fontsize=14, fontweight='bold',
    )
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    # --- Panel 3: Heatmap Overlay ---
    axes[2].imshow(heatmap_rgb)
    axes[2].set_title(
        f'Heatmap Overlay\nOccupancy: {occupancy}',
        fontsize=14, fontweight='bold',
        color={
            'LOW': 'green', 'MEDIUM': 'darkorange', 'HIGH': 'red'
        }.get(occupancy, 'black'),
    )
    axes[2].axis('off')

    plt.suptitle(
        f'Railway Crowd Monitoring  |  Count={count:.1f}  |  Status={occupancy}',
        fontsize=16, fontweight='bold', y=1.02,
    )
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"[Visualization] Saved → {save_path}")


# -----------------------------------------------------------------------
# Training loss plot
# -----------------------------------------------------------------------
def plot_training_losses(
    train_losses: list,
    val_losses: list,
    save_path: str,
):
    """Save a training / validation loss curve plot."""
    os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_losses, 'b-o', label='Train Loss', markersize=4)
    if val_losses:
        ax.plot(epochs, val_losses, 'r-s', label='Val Loss', markersize=4)
    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel('MSE Loss', fontsize=13)
    ax.set_title('CSRNet Training Loss', fontsize=15, fontweight='bold')
    ax.legend(fontsize=12)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[Visualization] Loss plot saved → {save_path}")
