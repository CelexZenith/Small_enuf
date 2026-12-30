"""Zero-dependency class pool and label constants (safe for offline inference)."""

from __future__ import annotations

from typing import Tuple

FAMILIAR_CLASSES: Tuple[str, ...] = (
    "cow",
    "buffalo",
    "goat",
    "sheep",
    "horse",
    "pig",
    "dog",
    "cat",
    "chicken",
)
EXPOSURE_CLASSES: Tuple[str, ...] = (
    "elephant",
    "squirrel",
    "butterfly",
    "spider",
    "rabbit",
)
TUNE_CLASSES: Tuple[str, ...] = ("camel", "fox", "bear", "zebra")
SEALED_CLASSES: Tuple[str, ...] = ("deer", "monkey", "donkey", "wild boar")
