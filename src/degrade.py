"""Synthetic camera degradation transforms for night stress testing (PLAN.md section 9).

All effects are synthetic approximations — NOT real infrared footage.
Every transform is deterministic given a NumPy Generator `rng`.
"""

from __future__ import annotations

import hashlib
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

from src.preprocess import to_rgb_with_exif

DEGRADATION_NAMES: Tuple[str, ...] = (
    "clean",
    "bright_1.0_noise",
    "bright_0.5_noise",
    "bright_0.25_noise",
    "bright_0.1_noise",
    "bright_0.05_noise",
    "ir_vignette",
    "motion_blur_3",
    "motion_blur_7",
    "motion_blur_11",
)


def make_image_rng(seed: int, key: str, condition: str) -> np.random.Generator:
    digest = hashlib.sha256(f"{seed}:{condition}:{key}".encode("utf-8")).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def _add_poisson_gaussian_noise(
    arr01: np.ndarray,
    rng: np.random.Generator,
    shot_scale: float = 0.015,
    read_std: float = 0.02,
) -> np.ndarray:
    """Apply approximate Poisson-Gaussian sensor noise in [0, 1] image space."""
    # Shot noise variance scales with signal intensity (via Poisson approximation).
    noisy = arr01.copy()
    if shot_scale > 0.0:
        shot_std = np.sqrt(np.clip(noisy, 0.0, 1.0)) * shot_scale
        noisy = noisy + rng.normal(0.0, 1.0, size=noisy.shape).astype(np.float32) * shot_std
    if read_std > 0.0:
        noisy = noisy + rng.normal(0.0, read_std, size=noisy.shape).astype(np.float32)
    return np.clip(noisy, 0.0, 1.0)


def apply_brightness_noise(
    img: Image.Image,
    brightness: float,
    rng: np.random.Generator,
    shot_scale: float = 0.02,
    read_std: float = 0.025,
) -> Image.Image:
    """Dim image by `brightness` factor and add Poisson-Gaussian sensor noise."""
    arr = np.asarray(to_rgb_with_exif(img), dtype=np.float32) / 255.0
    dimmed = np.clip(arr * float(brightness), 0.0, 1.0)
    # Real auto-gain camera noise grows at low light; keep read_std fixed so SNR drops realistically.
    noisy = _add_poisson_gaussian_noise(dimmed, rng=rng, shot_scale=shot_scale, read_std=read_std)
    return Image.fromarray(np.clip(noisy * 255.0, 0.0, 255.0).astype(np.uint8), mode="RGB")


def apply_ir_vignette(
    img: Image.Image,
    rng: np.random.Generator,
    edge_strength: float = 0.72,
    noise_std: float = 0.025,
) -> Image.Image:
    """Infrared-style greyscale with radial vignette and mild sensor grain."""
    arr = np.asarray(to_rgb_with_exif(img), dtype=np.float32) / 255.0
    lum = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy = (h - 1) * 0.5
    cx = (w - 1) * 0.5
    r2 = ((yy - cy) / max(1.0, cy)) ** 2 + ((xx - cx) / max(1.0, cx)) ** 2
    r2_norm = np.clip(r2 / 2.0, 0.0, 1.0)
    vignette = 1.0 - edge_strength * r2_norm

    out = lum * vignette
    out = out + rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    out = np.clip(out, 0.0, 1.0)
    rgb = np.stack([out, out, out], axis=-1)
    return Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")


def apply_motion_blur(img: Image.Image, kernel_size: int) -> Image.Image:
    """Horizontal motion blur with box kernel of width `kernel_size` (pure NumPy)."""
    k = int(kernel_size)
    if k <= 1:
        return to_rgb_with_exif(img)
    arr = np.asarray(to_rgb_with_exif(img), dtype=np.float32)
    pad_left = k // 2
    pad_right = k - 1 - pad_left
    padded = np.pad(arr, ((0, 0), (pad_left, pad_right), (0, 0)), mode="edge")
    # Fast vectorized horizontal average via cumulative sum.
    cs = np.cumsum(np.pad(padded, ((0, 0), (1, 0), (0, 0)), mode="constant"), axis=1)
    blurred = (cs[:, k:, :] - cs[:, :-k, :]) / float(k)
    return Image.fromarray(np.clip(blurred, 0.0, 255.0).astype(np.uint8), mode="RGB")


def apply_degradation(img: Image.Image, condition: str, seed: int = 42, key: str = "") -> Image.Image:
    """Apply a named degradation from DEGRADATION_NAMES deterministically."""
    if condition == "clean":
        return to_rgb_with_exif(img)
    if condition.startswith("bright_") and condition.endswith("_noise"):
        val = float(condition.split("_")[1])
        rng = make_image_rng(seed, key, condition)
        return apply_brightness_noise(img, brightness=val, rng=rng)
    if condition == "ir_vignette":
        rng = make_image_rng(seed, key, condition)
        return apply_ir_vignette(img, rng=rng)
    if condition.startswith("motion_blur_"):
        k = int(condition.rsplit("_", 1)[1])
        return apply_motion_blur(img, kernel_size=k)
    raise ValueError(f"Unknown degradation '{condition}'. Expected one of {DEGRADATION_NAMES}.")
