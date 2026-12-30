"""Tests for hashing, near-duplicate grouping, splitting, and leakage checks."""

from __future__ import annotations

import numpy as np
from PIL import Image

from src.splits import (
    check_leakage,
    compute_phash_int,
    deduplicate_and_group,
    filter_against_reference,
    format_phash,
    hamming_distance,
    hamming_distances_matrix,
    split_familiar,
)


def _rec(idx: int, label: str, phash: int, sha1: str | None = None, pool: str = "familiar", split: str = "") -> dict:
    return {
        "path": f"data/raw/src/{label}/{idx}.jpg",
        "label": label,
        "pool": pool,
        "split": split,
        "source": "src",
        "source_id": str(idx),
        "url": "",
        "licence": "CC0",
        "attribution": "",
        "sha1": sha1 if sha1 is not None else f"{idx:040x}",
        "phash": format_phash(phash),
        "width": 200,
        "height": 200,
    }


def test_hamming_matrix_matches_scalar_including_high_bit() -> None:
    a = [0, 0xFFFFFFFFFFFFFFFF, 0x8000000000000001]
    b = [0x000000000000000F, 0x8000000000000000]
    mat = hamming_distances_matrix(a, b)
    assert mat.shape == (3, 2)
    for i, ha in enumerate(a):
        for j, hb in enumerate(b):
            assert int(mat[i, j]) == hamming_distance(ha, hb)


def test_phash_computation_round_trip() -> None:
    img = Image.fromarray(np.zeros((128, 128, 3), dtype=np.uint8), mode="RGB")
    h = compute_phash_int(img)
    assert isinstance(h, int)
    assert 0 <= h < (1 << 64)


def test_deduplicate_collapses_near_dups_and_drops_conflicts() -> None:
    base = 0x123456789ABCDEF0
    near_same_label = base ^ 0b1111  # Hamming dist = 4 from base (duplicate)
    far_same_label = base ^ 0xFFF    # Hamming dist = 12 from base, 8 from near_same_label (distinct)
    conflict_a = 0xF0F0F0F0F0F0F0F0
    conflict_b = conflict_a ^ 0b0011  # Hamming dist = 2, different label

    records = [
        _rec(1, "cow", base),
        _rec(2, "cow", near_same_label),
        _rec(3, "cow", far_same_label),
        _rec(4, "cow", conflict_a),
        _rec(5, "buffalo", conflict_b),
    ]
    kept, dups, conflicts = deduplicate_and_group(records, max_dist=4)
    assert len(kept) == 2
    assert len(dups) == 1
    assert len(conflicts) == 2
    assert {r["source_id"] for r in conflicts} == {"4", "5"}


def test_split_familiar_deterministic_and_leak_free() -> None:
    # Build 20 distinct hashes per class (well spaced in Hamming distance).
    def _distinct_hash(k: int) -> int:
        # Spread bits using a multiplicative mixer and verify distinctness by construction.
        return ((k * 0x9E3779B97F4A7C15) ^ (k << 17)) & ((1 << 64) - 1)

    records = []
    idx = 0
    for label in ("cow", "dog", "cat"):
        for _ in range(20):
            records.append(_rec(idx, label, _distinct_hash(idx + 1)))
            idx += 1

    split_a, dups_a, conf_a = split_familiar(records, seed=42)
    split_b, dups_b, conf_b = split_familiar(records, seed=42)
    assert not dups_a and not conf_a and not dups_b and not conf_b
    assert [(r["source_id"], r["split"]) for r in split_a] == [(r["source_id"], r["split"]) for r in split_b]
    assert check_leakage(split_a) == []

    # Per-class 70/15/15 of 20 => 14 / 3 / 3.
    for label in ("cow", "dog", "cat"):
        counts = {s: sum(1 for r in split_a if r["label"] == label and r["split"] == s) for s in ("train", "val", "test")}
        assert counts == {"train": 14, "val": 3, "test": 3}


def test_filter_and_check_leakage_catch_cross_split_and_pool_leaks() -> None:
    h1 = 0x1111222233334444
    h2 = h1 ^ 0b111  # dist 3 <= 4
    h3 = 0xAAAAAAAAAAAAAAAA

    fam_train = _rec(1, "cow", h1, sha1="a" * 40, pool="familiar", split="train")
    fam_val_ok = _rec(2, "cow", h3, sha1="b" * 40, pool="familiar", split="val")
    fam_test_phash_leak = _rec(3, "cow", h2, sha1="c" * 40, pool="familiar", split="test")
    sealed_sha_leak = _rec(4, "deer", 0x5555666677778888, sha1="a" * 40, pool="sealed", split="sealed")
    sealed_phash_leak = _rec(5, "deer", h2, sha1="d" * 40, pool="sealed", split="sealed")
    sealed_clean = _rec(6, "deer", 0x0F0F0F0F0F0F0F0F, sha1="e" * 40, pool="sealed", split="sealed")

    assert check_leakage([fam_train, fam_val_ok, sealed_clean]) == []

    leaks_phash = check_leakage([fam_train, fam_test_phash_leak])
    assert any("pHash leakage" in msg for msg in leaks_phash)

    leaks_sha = check_leakage([fam_train, sealed_sha_leak])
    assert any("SHA-1 leakage" in msg for msg in leaks_sha)

    kept, dropped = filter_against_reference(
        [sealed_sha_leak, sealed_phash_leak, sealed_clean],
        [fam_train, fam_val_ok],
        max_dist=4,
    )
    assert [r["source_id"] for r in kept] == ["6"]
    assert {r["source_id"] for r in dropped} == {"4", "5"}


def test_real_manifest_has_no_leakage_if_present() -> None:
    import csv
    from pathlib import Path

    manifest_path = Path(__file__).resolve().parent.parent / "data" / "manifest.csv"
    if not manifest_path.exists():
        return
    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0
    violations = check_leakage(rows)
    assert violations == [], f"Leakage found in data/manifest.csv: {violations[:10]}"
