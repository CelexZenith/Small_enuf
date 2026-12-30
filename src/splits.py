"""Hashing, near-duplicate grouping, stratified splitting, and leakage checks.

Uses 64-bit perceptual hashes (imagehash.phash) converted via int(str(h), 16).
Requires NumPy >= 2.0 for vectorized np.bitwise_count Hamming distances.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from PIL import Image

PHASH_HAMMING_THRESHOLD: int = 4
MANIFEST_COLUMNS: Tuple[str, ...] = (
    "path",
    "label",
    "pool",
    "split",
    "source",
    "source_id",
    "url",
    "licence",
    "attribution",
    "sha1",
    "phash",
)


def compute_sha1(path: str | Path) -> str:
    """Compute hex SHA-1 digest of a file."""
    h = hashlib.sha1()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_phash_int(img: Image.Image) -> int:
    """Compute 64-bit perceptual hash integer via imagehash.phash."""
    import imagehash  # Local import so pure leakage checks on CSVs remain lightweight.

    h = imagehash.phash(img)
    return int(str(h), 16)


def parse_phash(value: int | str) -> int:
    """Parse a 64-bit pHash from int or hex string."""
    if isinstance(value, int):
        return value & ((1 << 64) - 1)
    s = str(value).strip()
    if s.startswith(("0x", "0X")):
        return int(s, 16) & ((1 << 64) - 1)
    return int(s, 16) & ((1 << 64) - 1)


def format_phash(value: int) -> str:
    """Format a 64-bit pHash integer as a 16-char zero-padded lowercase hex string."""
    return f"{parse_phash(value):016x}"


def hamming_distance(a: int | str, b: int | str) -> int:
    """Compute Hamming distance between two 64-bit pHashes."""
    return (parse_phash(a) ^ parse_phash(b)).bit_count()


def hamming_distances_matrix(
    hashes_a: Sequence[int | str],
    hashes_b: Sequence[int | str],
) -> np.ndarray:
    """Compute pairwise Hamming distances matrix (len(a), len(b)) using NumPy 2 bitwise_count."""
    a = np.array([parse_phash(x) for x in hashes_a], dtype=np.uint64)
    b = np.array([parse_phash(x) for x in hashes_b], dtype=np.uint64)
    if a.size == 0 or b.size == 0:
        return np.zeros((a.size, b.size), dtype=np.uint8)
    xor = a[:, None] ^ b[None, :]
    return np.bitwise_count(xor)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _find_groups(records: Sequence[dict], max_dist: int = PHASH_HAMMING_THRESHOLD, chunk_size: int = 512) -> Dict[int, List[int]]:
    """Group record indices sharing exact SHA-1 or pHash Hamming distance <= max_dist."""
    n = len(records)
    uf = _UnionFind(n)

    sha_map: Dict[str, int] = {}
    for i, rec in enumerate(records):
        sha = str(rec.get("sha1", ""))
        if sha:
            if sha in sha_map:
                uf.union(i, sha_map[sha])
            else:
                sha_map[sha] = i

    hashes = np.array([parse_phash(r["phash"]) for r in records], dtype=np.uint64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        block = hashes[start:end]
        # Compare block against [start..n) to avoid redundant symmetric comparisons.
        rhs = hashes[start:]
        dists = np.bitwise_count(block[:, None] ^ rhs[None, :])
        local_i, local_j = np.where(dists <= max_dist)
        for li, lj in zip(local_i.tolist(), local_j.tolist()):
            gi = start + li
            gj = start + lj
            if gi < gj:
                uf.union(gi, gj)

    groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    return groups


def deduplicate_and_group(
    records: Sequence[dict],
    max_dist: int = PHASH_HAMMING_THRESHOLD,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Deduplicate records by SHA-1 and pHash <= max_dist.

    Drops any group with conflicting labels. Returns:
        (kept_records, dropped_duplicates, dropped_conflicts)
    """
    if not records:
        return [], [], []

    groups = _find_groups(records, max_dist=max_dist)
    kept: List[dict] = []
    dropped_dups: List[dict] = []
    dropped_conflicts: List[dict] = []

    for indices in sorted(groups.values(), key=lambda idxs: min(idxs)):
        labels = {str(records[i]["label"]) for i in indices}
        if len(labels) > 1:
            for i in indices:
                dropped_conflicts.append(dict(records[i]))
            continue

        # Deterministic representative: prefer higher pixel area when present, then sorted path.
        def _sort_key(idx: int) -> Tuple[int, str]:
            r = records[idx]
            area = int(r.get("width", 0)) * int(r.get("height", 0))
            return (-area, str(r.get("path", "")))

        ordered = sorted(indices, key=_sort_key)
        kept.append(dict(records[ordered[0]]))
        for idx in ordered[1:]:
            dropped_dups.append(dict(records[idx]))

    return kept, dropped_dups, dropped_conflicts


def split_familiar(
    records: Sequence[dict],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
    max_dist: int = PHASH_HAMMING_THRESHOLD,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Deduplicate and stratified-split familiar records into train/val/test.

    Returns (split_records, dropped_duplicates, dropped_conflicts).
    """
    if not np.isclose(train_frac + val_frac + test_frac, 1.0, atol=1e-6):
        raise ValueError("train_frac + val_frac + test_frac must sum to 1.0.")

    kept, dropped_dups, dropped_conflicts = deduplicate_and_group(records, max_dist=max_dist)
    rng = np.random.default_rng(seed)

    by_label: Dict[str, List[dict]] = defaultdict(list)
    for rec in kept:
        by_label[str(rec["label"])].append(rec)

    out: List[dict] = []
    for label in sorted(by_label.keys()):
        items = sorted(by_label[label], key=lambda r: (str(r.get("sha1", "")), str(r.get("path", ""))))
        perm = rng.permutation(len(items))
        n = len(items)
        n_train = int(round(n * train_frac))
        n_val = int(round(n * val_frac))
        if n >= 3:
            n_train = max(1, min(n - 2, n_train))
            n_val = max(1, min(n - n_train - 1, n_val))
        for pos, idx in enumerate(perm.tolist()):
            rec = dict(items[idx])
            if pos < n_train:
                rec["split"] = "train"
            elif pos < n_train + n_val:
                rec["split"] = "val"
            else:
                rec["split"] = "test"
            out.append(rec)

    return out, dropped_dups, dropped_conflicts


def filter_against_reference(
    candidate_records: Sequence[dict],
    reference_records: Sequence[dict],
    max_dist: int = PHASH_HAMMING_THRESHOLD,
    chunk_size: int = 512,
) -> Tuple[List[dict], List[dict]]:
    """Drop candidate records matching any reference SHA-1 or pHash Hamming distance <= max_dist."""
    if not candidate_records:
        return [], []
    if not reference_records:
        return [dict(r) for r in candidate_records], []

    ref_shas = {str(r["sha1"]) for r in reference_records if r.get("sha1")}
    ref_hashes = np.array([parse_phash(r["phash"]) for r in reference_records], dtype=np.uint64)

    kept: List[dict] = []
    dropped: List[dict] = []
    cand_hashes = np.array([parse_phash(r["phash"]) for r in candidate_records], dtype=np.uint64)

    for start in range(0, len(candidate_records), chunk_size):
        end = min(len(candidate_records), start + chunk_size)
        block_hashes = cand_hashes[start:end]
        dists = np.bitwise_count(block_hashes[:, None] ^ ref_hashes[None, :])
        min_dists = dists.min(axis=1)
        for offset, min_d in enumerate(min_dists.tolist()):
            rec = dict(candidate_records[start + offset])
            sha = str(rec.get("sha1", ""))
            if (sha and sha in ref_shas) or min_d <= max_dist:
                dropped.append(rec)
            else:
                kept.append(rec)

    return kept, dropped


def check_leakage(
    records: Sequence[dict],
    max_dist: int = PHASH_HAMMING_THRESHOLD,
    chunk_size: int = 512,
) -> List[str]:
    """Return a list of leakage violations (empty list means no leakage detected).

    Checks:
    1. No exact SHA-1 appears in two different pools, or two different splits within a pool.
    2. No pair of images in different pools, or different splits within a pool, has
       pHash Hamming distance <= max_dist.
    """
    violations: List[str] = []
    n = len(records)
    if n <= 1:
        return violations

    buckets = [(str(r.get("pool", "")), str(r.get("split", ""))) for r in records]
    paths = [str(r.get("path", f"idx:{i}")) for i, r in enumerate(records)]
    shas = [str(r.get("sha1", "")) for r in records]

    # Exact SHA-1 check
    seen_sha: Dict[str, int] = {}
    for i, sha in enumerate(shas):
        if not sha:
            continue
        if sha in seen_sha:
            j = seen_sha[sha]
            if buckets[i] != buckets[j]:
                violations.append(
                    f"SHA-1 leakage ({sha[:10]}...): {paths[j]} {buckets[j]} <-> {paths[i]} {buckets[i]}"
                )
        else:
            seen_sha[sha] = i

    # Near-duplicate pHash check
    hashes = np.array([parse_phash(r["phash"]) for r in records], dtype=np.uint64)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        block = hashes[start:end]
        rhs = hashes[start:]
        dists = np.bitwise_count(block[:, None] ^ rhs[None, :])
        local_i, local_j = np.where(dists <= max_dist)
        for li, lj in zip(local_i.tolist(), local_j.tolist()):
            gi = start + li
            gj = start + lj
            if gi < gj and buckets[gi] != buckets[gj]:
                d = int(dists[li, lj])
                violations.append(
                    f"pHash leakage (dist={d}): {paths[gi]} {buckets[gi]} <-> {paths[gj]} {buckets[gj]}"
                )

    return violations
