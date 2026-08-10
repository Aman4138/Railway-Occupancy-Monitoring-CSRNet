"""
utils/density_generator.py

Adaptive Gaussian density map generation from ShanghaiTech .mat annotations.
Density sum is preserved to equal the actual head count.
"""

import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter
from scipy.spatial import KDTree
import os


def load_mat_annotation(mat_path: str) -> np.ndarray:
    """
    Load head annotations from a ShanghaiTech .mat file.

    Returns:
        points: np.ndarray of shape (N, 2) with (col, row) coordinates.
                Returns empty array if file is invalid or has no annotations.
    """
    if not os.path.isfile(mat_path):
        raise FileNotFoundError(f"[density_generator] .mat file not found: {mat_path}")

    try:
        mat = sio.loadmat(mat_path)
    except Exception as e:
        raise ValueError(f"[density_generator] Failed to load .mat file '{mat_path}': {e}")

    # ShanghaiTech annotation key
    if 'image_info' in mat:
        # Part A / Part B standard format
        try:
            points = mat['image_info'][0, 0][0, 0][0].astype(np.float32)
        except (IndexError, KeyError):
            points = np.empty((0, 2), dtype=np.float32)
    elif 'annPoints' in mat:
        points = mat['annPoints'].astype(np.float32)
    else:
        # Fallback: try any 2-column numeric array
        for key, val in mat.items():
            if key.startswith('_'):
                continue
            arr = np.array(val)
            if arr.ndim == 2 and arr.shape[1] == 2:
                points = arr.astype(np.float32)
                break
        else:
            points = np.empty((0, 2), dtype=np.float32)

    return points


def generate_density_map(
    image_shape: tuple,
    points: np.ndarray,
    adaptive: bool = True,
    fixed_sigma: float = 15.0,
    k_nearest: int = 3,
) -> np.ndarray:
    """
    Generate a Gaussian density map from head point annotations.

    Args:
        image_shape : (H, W) of the image.
        points      : (N, 2) array of (col, row) = (x, y) head positions.
        adaptive    : Use adaptive sigma based on k-nearest neighbors.
        fixed_sigma : Sigma when adaptive=False.
        k_nearest   : Number of nearest neighbors for adaptive sigma.

    Returns:
        density: np.ndarray of shape (H, W), dtype float32.
                 density.sum() ≈ number of heads.
    """
    H, W = image_shape
    density = np.zeros((H, W), dtype=np.float32)

    if len(points) == 0:
        return density

    # Clip points to image bounds
    pts = points.copy()
    pts[:, 0] = np.clip(pts[:, 0], 0, W - 1)  # x / col
    pts[:, 1] = np.clip(pts[:, 1], 0, H - 1)  # y / row

    if adaptive and len(pts) > k_nearest:
        # Build KD-tree on (row, col) = (y, x) for distance computation
        tree = KDTree(pts[:, ::-1])  # swap to (y, x)
        distances, _ = tree.query(pts[:, ::-1], k=k_nearest + 1)
        # distances[:, 0] is self (0), so use columns 1..k
        avg_dist = distances[:, 1:].mean(axis=1)
    else:
        avg_dist = None

    for i, pt in enumerate(pts):
        x, y = int(round(pt[0])), int(round(pt[1]))
        x = min(x, W - 1)
        y = min(y, H - 1)

        # Determine sigma
        if avg_dist is not None:
            sigma = max(avg_dist[i] * 0.3, 1.0)
        else:
            sigma = fixed_sigma

        # Place a delta, then blur
        point_map = np.zeros((H, W), dtype=np.float32)
        point_map[y, x] = 1.0
        point_map = gaussian_filter(point_map, sigma=sigma)

        # Normalise so each head contributes exactly 1 to the sum
        s = point_map.sum()
        if s > 0:
            point_map /= s

        density += point_map

    return density


def generate_and_save(
    images_dir: str,
    annotations_dir: str,
    output_dir: str,
    adaptive: bool = True,
    fixed_sigma: float = 15.0,
    k_nearest: int = 3,
    verbose: bool = True,
) -> int:
    """
    Batch-generate density maps for all images in images_dir.

    Args:
        images_dir      : Directory containing .jpg images.
        annotations_dir : Directory containing .mat annotation files.
        output_dir      : Directory where .npy density maps are saved.
        adaptive        : Use adaptive Gaussian sigma.
        fixed_sigma     : Fixed sigma (used when adaptive=False or <4 neighbors).
        k_nearest       : Neighbors for adaptive sigma.
        verbose         : Print progress.

    Returns:
        Number of density maps successfully generated.
    """
    from PIL import Image

    images_dir      = os.path.normpath(images_dir)
    annotations_dir = os.path.normpath(annotations_dir)
    output_dir      = os.path.normpath(output_dir)

    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"[density_generator] Images directory not found: {images_dir}")
    if not os.path.isdir(annotations_dir):
        raise FileNotFoundError(f"[density_generator] Annotations directory not found: {annotations_dir}")

    os.makedirs(output_dir, exist_ok=True)

    img_files = sorted([
        f for f in os.listdir(images_dir)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    if not img_files:
        raise FileNotFoundError(f"[density_generator] No images found in: {images_dir}")

    generated = 0
    errors    = 0

    for img_name in img_files:
        stem    = os.path.splitext(img_name)[0]          # e.g. "IMG_1"
        img_path = os.path.join(images_dir, img_name)

        # ShanghaiTech annotation files are named GT_<stem>.mat
        mat_name = f"GT_{stem}.mat"
        mat_path = os.path.join(annotations_dir, mat_name)

        if not os.path.isfile(mat_path):
            if verbose:
                print(f"  [WARN] Annotation not found for {img_name}: {mat_path}")
            errors += 1
            continue

        try:
            img   = Image.open(img_path).convert('RGB')
            H, W  = img.size[1], img.size[0]
            points = load_mat_annotation(mat_path)

            density = generate_density_map(
                image_shape=(H, W),
                points=points,
                adaptive=adaptive,
                fixed_sigma=fixed_sigma,
                k_nearest=k_nearest,
            )

            out_path = os.path.join(output_dir, f"{stem}.npy")
            np.save(out_path, density)
            generated += 1

            if verbose:
                print(f"  [OK] {img_name:30s} | heads={len(points):5d} | "
                      f"density_sum={density.sum():.1f} | saved → {out_path}")

        except Exception as e:
            if verbose:
                print(f"  [ERROR] Failed for {img_name}: {e}")
            errors += 1

    if verbose:
        print(f"\n[density_generator] Done — {generated} maps saved, {errors} errors.")

    return generated
