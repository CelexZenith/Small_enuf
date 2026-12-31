"""Image preprocessing and augmentation (single source of truth).

The evaluation / inference path uses ONLY Pillow and NumPy so that inference.py
never imports PyTorch. Training augmentation helpers lazily import torchvision
only when called.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageOps

IMAGE_SIZE: int = 128
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
LETTERBOX_FILL: Tuple[int, int, int] = (114, 114, 114)

_MEAN_ARR = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
_STD_ARR = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def to_rgb_with_exif(
    img: Image.Image,
    fill_color: Tuple[int, int, int] = LETTERBOX_FILL,
) -> Image.Image:
    """Fix EXIF orientation and convert any mode (RGB, L, LA, RGBA, P, etc.) to RGB."""
    img = ImageOps.exif_transpose(img)
    if img.mode == "RGB":
        return img
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*fill_color, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


def letterbox_rgb(
    img: Image.Image,
    size: int = IMAGE_SIZE,
    fill_color: Tuple[int, int, int] = LETTERBOX_FILL,
) -> Image.Image:
    """Convert to RGB with EXIF fix and letterbox to (size, size) keeping full frame."""
    rgb = to_rgb_with_exif(img, fill_color=fill_color)
    w, h = rgb.size
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid image dimensions: {rgb.size}")

    scale = min(size / w, size / h)
    new_w = max(1, min(size, int(round(w * scale))))
    new_h = max(1, min(size, int(round(h * scale))))

    if (new_w, new_h) != (w, h):
        resample = Image.Resampling.BILINEAR
        rgb = rgb.resize((new_w, new_h), resample=resample)

    canvas = Image.new("RGB", (size, size), fill_color)
    offset_x = (size - new_w) // 2
    offset_y = (size - new_h) // 2
    canvas.paste(rgb, (offset_x, offset_y))
    return canvas


def normalize_hwc_to_chw(arr_uint8: np.ndarray) -> np.ndarray:
    """Convert HWC uint8 RGB image to normalized float32 CHW array."""
    x = arr_uint8.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))
    x = (x - _MEAN_ARR) / _STD_ARR
    return np.ascontiguousarray(x, dtype=np.float32)


def preprocess_pil(img: Image.Image, size: int = IMAGE_SIZE) -> np.ndarray:
    """Deterministic evaluation preprocessing: EXIF fix -> RGB -> letterbox -> ImageNet norm.

    Returns float32 array of shape (3, size, size).
    """
    boxed = letterbox_rgb(img, size=size)
    return normalize_hwc_to_chw(np.asarray(boxed, dtype=np.uint8))


def preprocess_image(path: str | Path, size: int = IMAGE_SIZE) -> np.ndarray:
    """Load an image from disk and return normalized float32 CHW array (3, size, size)."""
    with Image.open(Path(path)) as img:
        return preprocess_pil(img, size=size)


def apply_night_transform_pil(
    img: Image.Image,
    rng: np.random.Generator,
    grey_prob: float = 0.6,
    gamma_range: Tuple[float, float] = (1.0, 2.2),
    brightness_range: Tuple[float, float] = (0.25, 1.0),
    noise_std_max: float = 0.05,
) -> Image.Image:
    """Apply synthetic night-camera transform (PLAN.md section 5) deterministically from rng."""
    rgb = to_rgb_with_exif(img)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0

    if rng.random() < grey_prob:
        # Luminance greyscale replicated to 3 channels
        lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        arr = np.stack([lum, lum, lum], axis=-1)

    gamma = float(rng.uniform(*gamma_range))
    arr = np.power(np.clip(arr, 0.0, 1.0), gamma)

    brightness = float(rng.uniform(*brightness_range))
    arr = arr * brightness

    noise_std = float(rng.uniform(0.0, noise_std_max))
    if noise_std > 0.0:
        arr = arr + rng.normal(0.0, noise_std, size=arr.shape).astype(np.float32)

    arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def build_train_transform(
    size: int = IMAGE_SIZE,
    standard_aug: bool = False,
    night_aug: bool = False,
    night_prob: float = 0.4,
    seed: int | None = None,
):
    """Build a torchvision training transform pipeline (lazily imports torchvision).

    Note: Phase 2/3 training code consumes this helper. Evaluation always uses
    preprocess_pil / preprocess_image directly.
    """
    from torchvision import transforms  # Lazy import to keep inference torch-free.

    rng = np.random.default_rng(seed)

    ops = [transforms.Lambda(lambda im: to_rgb_with_exif(im))]
    if standard_aug:
        ops.extend(
            [
                transforms.RandomResizedCrop(size, scale=(0.5, 1.0)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.04),
            ]
        )
    else:
        ops.append(transforms.Lambda(lambda im: letterbox_rgb(im, size=size)))

    if night_aug:
        import torch  # Already inside lazy torchvision block; keeps multi-worker DataLoader RNG independent.

        def _maybe_night(im: Image.Image) -> Image.Image:
            if float(torch.rand(1).item()) < night_prob:
                sample_seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
                return apply_night_transform_pil(im, rng=np.random.default_rng(sample_seed))
            return im

        ops.append(transforms.Lambda(_maybe_night))

    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(ops)
