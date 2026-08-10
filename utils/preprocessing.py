"""
utils/preprocessing.py

Image and density map preprocessing for CSRNet training and inference.
- Count-preserving density resizing
- ImageNet normalization
- Augmentation helpers
"""

import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image


# ImageNet statistics
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# Make multiple of 8 so CSRNet output aligns exactly to input/8
PATCH_MULTIPLE = 8


# -----------------------------------------------------------------------
# Tensor transform for images
# -----------------------------------------------------------------------
image_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def make_multiple_of_8(n: int) -> int:
    """Round down to the nearest multiple of 8."""
    return (n // PATCH_MULTIPLE) * PATCH_MULTIPLE


def resize_image_keep_ratio(
    img: np.ndarray,
    max_size: int = 1024,
) -> np.ndarray:
    """
    Resize image so its longer side ≤ max_size, keeping aspect ratio.
    Width and height are also rounded to multiples of 8.
    """
    H, W = img.shape[:2]
    scale = min(max_size / max(H, W), 1.0)
    new_H = make_multiple_of_8(int(H * scale))
    new_W = make_multiple_of_8(int(W * scale))
    new_H = max(new_H, 8)
    new_W = max(new_W, 8)
    return cv2.resize(img, (new_W, new_H), interpolation=cv2.INTER_LINEAR)


def resize_density_count_preserving(
    density: np.ndarray,
    target_H: int,
    target_W: int,
) -> np.ndarray:
    """
    Resize a density map while preserving its sum (crowd count).

    The standard approach:
      1. Resize using bilinear interpolation.
      2. Re-scale values so sum is preserved.
    """
    original_sum = density.sum()

    resized = cv2.resize(
        density.astype(np.float32),
        (target_W, target_H),
        interpolation=cv2.INTER_LINEAR,
    )

    # Preserve count
    new_sum = resized.sum()
    if new_sum > 1e-6:
        resized = resized * (original_sum / new_sum)

    return resized.astype(np.float32)


def preprocess_image_for_inference(
    img_bgr: np.ndarray,
    max_size: int = 1024,
) -> tuple:
    """
    Prepare a BGR OpenCV image for CSRNet inference.

    Returns:
        tensor : torch.Tensor  [1, 3, H, W]  on CPU
        orig_H : original height
        orig_W : original width
    """
    orig_H, orig_W = img_bgr.shape[:2]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_rgb = resize_image_keep_ratio(img_rgb, max_size=max_size)

    pil_img = Image.fromarray(img_rgb)
    tensor  = image_transform(pil_img).unsqueeze(0)  # [1, 3, H, W]

    return tensor, orig_H, orig_W


def preprocess_density_for_training(
    density: np.ndarray,
    img_H: int,
    img_W: int,
) -> np.ndarray:
    """
    Resize density map to match CSRNet output resolution (img/8).

    CSRNet down-samples by 8 (3 max-pools), so output is img_H//8 × img_W//8.
    """
    target_H = make_multiple_of_8(img_H) // 8
    target_W = make_multiple_of_8(img_W) // 8
    target_H = max(target_H, 1)
    target_W = max(target_W, 1)
    return resize_density_count_preserving(density, target_H, target_W)


def augment_pair(img_rgb: np.ndarray, density: np.ndarray) -> tuple:
    """
    Random horizontal flip augmentation applied to both image and density.

    Returns:
        img_rgb  : np.ndarray [H, W, 3]
        density  : np.ndarray [H, W]
    """
    if np.random.rand() > 0.5:
        img_rgb = np.fliplr(img_rgb).copy()
        density = np.fliplr(density).copy()
    return img_rgb, density
