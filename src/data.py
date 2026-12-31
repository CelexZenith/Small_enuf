"""Dataset loading, resizing cache, fixed night-val generation, and class weights.

Safety guarantees:
  - Training/dev helpers refuse to load 'test' or 'sealed' splits unless explicitly allowed.
  - All evaluation preprocessing delegates to src.preprocess (single source of truth).
  - DataLoader uses num_workers=0 on Windows.
"""

from __future__ import annotations

import csv
import hashlib
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset

from src.constants import FAMILIAR_CLASSES
from src.preprocess import (
    IMAGE_SIZE,
    apply_night_transform_pil,
    build_train_transform,
    letterbox_rgb,
    preprocess_pil,
    to_rgb_with_exif,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "data" / "manifest.csv"
CACHE_128_ROOT = REPO_ROOT / "data" / "cache" / "128"
CACHE_AUG_ROOT = REPO_ROOT / "data" / "cache" / "aug256"
NIGHT_VAL_ROOT = REPO_ROOT / "data" / "night_val"

CLASS_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(FAMILIAR_CLASSES)}


def load_manifest(manifest_path: str | Path = DEFAULT_MANIFEST) -> List[dict]:
    p = Path(manifest_path)
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def filter_rows(
    rows: Sequence[dict],
    pool: str,
    split: str | None = None,
    *,
    allow_test: bool = False,
    allow_sealed: bool = False,
) -> List[dict]:
    """Filter manifest rows with strict guards against accidental test/sealed access."""
    if pool == "sealed" and not allow_sealed:
        raise RuntimeError("Refusing to load sealed pool outside scripts/final_eval.py.")
    if split == "test" and not allow_test:
        raise RuntimeError("Refusing to load familiar test split outside final evaluation.")
    out = []
    for r in rows:
        if r["pool"] != pool:
            continue
        if split is not None and r["split"] != split:
            continue
        out.append(dict(r))
    return out


def _cache_rel_png(rel_path: str) -> Path:
    return Path(rel_path).with_suffix(".png")


def _cache_rel_jpg(rel_path: str) -> Path:
    return Path(rel_path).with_suffix(".jpg")


def ensure_eval_cache(
    rows: Sequence[dict],
    cache_root: Path = CACHE_128_ROOT,
    size: int = IMAGE_SIZE,
) -> Dict[str, Path]:
    """Ensure letterboxed 128x128 PNG copies exist for the given rows only."""
    mapping: Dict[str, Path] = {}
    created = 0
    for r in rows:
        rel = r["path"]
        dst = cache_root / _cache_rel_png(rel)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(REPO_ROOT / rel) as im:
                boxed = letterbox_rgb(im, size=size)
                boxed.save(dst, format="PNG")
            created += 1
        mapping[rel] = dst
    if created:
        print(f"  [cache] created {created} letterboxed {size}x{size} PNGs in {cache_root.as_posix()}")
    return mapping


def ensure_aug_cache(
    rows: Sequence[dict],
    cache_root: Path = CACHE_AUG_ROOT,
    max_side: int = 256,
) -> Dict[str, Path]:
    """Ensure aspect-preserving RGB JPEGs (longest side <= max_side, no letterbox bars) for aug."""
    mapping: Dict[str, Path] = {}
    created = 0
    for r in rows:
        rel = r["path"]
        dst = cache_root / _cache_rel_jpg(rel)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(REPO_ROOT / rel) as im:
                rgb = to_rgb_with_exif(im)
                if max(rgb.size) > max_side:
                    rgb.thumbnail((max_side, max_side), Image.Resampling.BILINEAR)
                rgb.save(dst, format="JPEG", quality=95)
            created += 1
        mapping[rel] = dst
    if created:
        print(f"  [cache] created {created} aug-ready <= {max_side}px JPEGs in {cache_root.as_posix()}")
    return mapping


def ensure_night_val_cache(
    val_rows: Sequence[dict],
    night_dir: Path = NIGHT_VAL_ROOT,
    seed: int = 42,
    size: int = IMAGE_SIZE,
) -> Dict[str, Path]:
    """Create a FIXED, deterministically seeded night-transformed copy of familiar validation.

    Each image uses a seed derived from (seed, sha1), so ordering never changes results.
    Existing files are reused verbatim and never regenerated between runs.
    """
    mapping: Dict[str, Path] = {}
    created = 0
    for r in val_rows:
        if r["pool"] != "familiar" or r["split"] != "val":
            raise RuntimeError(f"ensure_night_val_cache expects familiar/val rows only, got {r['pool']}/{r['split']}")
        rel = r["path"]
        dst = night_dir / _cache_rel_png(rel)
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(f"{seed}:{r['sha1']}".encode("utf-8")).digest()
            img_seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(img_seed)
            with Image.open(REPO_ROOT / rel) as im:
                night_im = apply_night_transform_pil(im, rng=rng)
                boxed = letterbox_rgb(night_im, size=size)
                boxed.save(dst, format="PNG")
            created += 1
        mapping[rel] = dst
    if created:
        print(f"  [night-val] generated {created} fixed night-val images (seed={seed}) in {night_dir.as_posix()}")
    return mapping


def compute_class_weights(
    train_rows: Sequence[dict],
    num_classes: int = len(FAMILIAR_CLASSES),
    ratio_threshold: float = 2.0,
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Return balanced CE class weights if max/min class ratio > ratio_threshold, else None."""
    counts = Counter(CLASS_TO_IDX[r["label"]] for r in train_rows)
    if len(counts) != num_classes:
        missing = [FAMILIAR_CLASSES[i] for i in range(num_classes) if i not in counts]
        raise ValueError(f"Training split missing classes: {missing}")
    max_c = max(counts.values())
    min_c = min(counts.values())
    ratio = max_c / max(1, min_c)
    info = {
        "ratio": float(ratio),
        "threshold": float(ratio_threshold),
        "applied": bool(ratio > ratio_threshold),
    }
    if ratio <= ratio_threshold:
        return None, info
    total = sum(counts.values())
    weights = np.array([total / (num_classes * counts[c]) for c in range(num_classes)], dtype=np.float32)
    weights = weights / weights.mean()
    info["weights"] = {FAMILIAR_CLASSES[c]: round(float(weights[c]), 4) for c in range(num_classes)}
    return torch.from_numpy(weights), info


def subsample_per_class(rows: Sequence[dict], max_per_class: int, seed: int = 42) -> List[dict]:
    """Deterministically subsample up to max_per_class rows per label."""
    rng = np.random.default_rng(seed)
    by_label: Dict[str, List[dict]] = {}
    for r in rows:
        by_label.setdefault(r["label"], []).append(r)
    out: List[dict] = []
    for label in sorted(by_label.keys()):
        items = sorted(by_label[label], key=lambda x: x["path"])
        idx = rng.permutation(len(items))[:max_per_class]
        for i in idx.tolist():
            out.append(items[i])
    return out


class ManifestDataset(Dataset):
    """PyTorch Dataset backed by manifest rows and cached images."""

    def __init__(
        self,
        rows: Sequence[dict],
        path_map: Dict[str, Path] | None = None,
        train_transform=None,
        size: int = IMAGE_SIZE,
        has_familiar_labels: bool = True,
        allow_test: bool = False,
        allow_sealed: bool = False,
    ) -> None:
        super().__init__()
        for r in rows:
            if r["pool"] == "sealed" and not allow_sealed:
                raise RuntimeError("ManifestDataset blocked sealed row outside final_eval.py.")
            if r["split"] == "test" and not allow_test:
                raise RuntimeError("ManifestDataset blocked familiar/test row.")
        self.rows = list(rows)
        self.path_map = path_map
        self.train_transform = train_transform
        self.size = size
        self.has_familiar_labels = has_familiar_labels

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        rel = r["path"]
        img_path = self.path_map[rel] if (self.path_map is not None and rel in self.path_map) else (REPO_ROOT / rel)
        with Image.open(img_path) as im:
            im = ImageOps.exif_transpose(im)
            if self.train_transform is not None:
                x = self.train_transform(im)
            else:
                arr = preprocess_pil(im, size=self.size)
                x = torch.from_numpy(arr)
        label = CLASS_TO_IDX[r["label"]] if self.has_familiar_labels else -1
        return x, label, rel


def make_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = False,
    num_workers: int | None = None,
    seed: int = 42,
) -> DataLoader:
    if num_workers is None:
        num_workers = 0 if sys.platform == "win32" else min(4, os.cpu_count() or 1)
    gen = torch.Generator()
    gen.manual_seed(seed)
    pin = torch.cuda.is_available()
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin,
        generator=gen if shuffle else None,
    )
