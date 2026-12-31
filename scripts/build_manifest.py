"""Build data/manifest.csv, verify zero leakage, save counts table, and make contact sheets.

Implements PLAN.md section 4.3:
  - Reads metadata sidecars from data/raw/<source>/_meta.jsonl
  - Respects optional data/excluded.txt (one `source:source_id` or relative POSIX path per line)
  - Drops unreadable files and images with short side < 64 px
  - Computes SHA-1 and 64-bit pHash (imagehash.phash)
  - Deduplicates familiar (pHash Hamming <= 4), drops label conflicts, splits 70/15/15 seed=42
  - Deduplicates exposure/tune/sealed internally and drops any match against earlier pools
  - Saves data/manifest.csv, results/data_counts.csv, and data/contact_sheets/<pool>_<class>.jpg
  - Fails with non-zero exit if any leakage is detected or any familiar class has < 200 images
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from PIL import Image, ImageDraw, ImageOps
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.constants import EXPOSURE_CLASSES, FAMILIAR_CLASSES, SEALED_CLASSES, TUNE_CLASSES
from src.splits import (
    MANIFEST_COLUMNS,
    PHASH_HAMMING_THRESHOLD,
    check_leakage,
    compute_phash_int,
    compute_sha1,
    deduplicate_and_group,
    filter_against_reference,
    format_phash,
    split_familiar,
)

RAW_ROOT = REPO_ROOT / "data" / "raw"
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.csv"
EXCLUDED_PATH = REPO_ROOT / "data" / "excluded.txt"
COUNTS_PATH = REPO_ROOT / "results" / "data_counts.csv"
CONTACT_DIR = REPO_ROOT / "data" / "contact_sheets"
MIN_SHORT_SIDE = 64
MIN_FAMILIAR_PER_CLASS = 200

POOL_MAP: Dict[str, str] = {}
for _c in FAMILIAR_CLASSES:
    POOL_MAP[_c] = "familiar"
for _c in EXPOSURE_CLASSES:
    POOL_MAP[_c] = "exposure"
for _c in TUNE_CLASSES:
    POOL_MAP[_c] = "tune"
for _c in SEALED_CLASSES:
    POOL_MAP[_c] = "sealed"


def load_excluded(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    items: Set[str] = set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        items.add(s)
    return items


def is_blank_or_flat(rgb_im: Image.Image) -> bool:
    """Reject near-blank, solid-color, or featureless sky/ground frames uniformly across pools."""
    small = np.asarray(rgb_im.resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
    gray = 0.299 * small[:, :, 0] + 0.587 * small[:, :, 1] + 0.114 * small[:, :, 2]
    gray_std = float(gray.std())
    center_std = float(gray[32:96, 32:96].std())
    gx = float(np.abs(np.diff(gray, axis=1)).mean())
    gy = float(np.abs(np.diff(gray, axis=0)).mean())
    edge_mean = 0.5 * (gx + gy)
    return gray_std < 10.0 or center_std < 6.0 or (edge_mean < 1.8 and center_std < 15.0)


def load_raw_records(excluded: Set[str]) -> Tuple[List[dict], Dict[str, int]]:
    stats = Counter()
    records: List[dict] = []

    for meta_file in sorted(RAW_ROOT.glob("*/_meta.jsonl")):
        with meta_file.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                row = json.loads(ln)
                rel_path = str(row["path"]).replace("\\", "/")
                sid_key = f"{row['source']}:{row['source_id']}"
                if rel_path in excluded or sid_key in excluded or row["source_id"] in excluded:
                    stats["excluded_manual"] += 1
                    continue
                label = str(row["label"]).strip().lower()
                pool = POOL_MAP.get(label)
                if pool is None:
                    stats["unknown_label"] += 1
                    continue
                full_path = REPO_ROOT / rel_path
                if not full_path.exists():
                    stats["missing_file"] += 1
                    continue
                try:
                    with Image.open(full_path) as im:
                        im = ImageOps.exif_transpose(im)
                        w, h = im.size
                        if min(w, h) < MIN_SHORT_SIDE:
                            stats["too_small"] += 1
                            continue
                        rgb = im.convert("RGB")
                        if is_blank_or_flat(rgb):
                            stats["blank_or_flat"] += 1
                            continue
                        ph = compute_phash_int(rgb)
                except Exception:
                    stats["unreadable"] += 1
                    continue

                sha = compute_sha1(full_path)
                records.append(
                    {
                        "path": rel_path,
                        "label": label,
                        "pool": pool,
                        "split": "",
                        "source": str(row["source"]),
                        "source_id": str(row["source_id"]),
                        "url": str(row.get("url", "")),
                        "licence": str(row.get("licence", "")),
                        "attribution": str(row.get("attribution", "")),
                        "sha1": sha,
                        "phash": format_phash(ph),
                        "width": w,
                        "height": h,
                    }
                )
    return records, dict(stats)


def save_manifest(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = sorted(records, key=lambda r: (r["pool"], r["label"], r["split"], r["source"], r["path"]))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for r in ordered:
            writer.writerow(r)


def save_counts(records: List[dict], path: Path) -> Dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    fam_totals: Counter = Counter()
    for r in records:
        counts[(r["pool"], r["label"], r["source"], r["split"])] += 1
        if r["pool"] == "familiar":
            fam_totals[r["label"]] += 1

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pool", "label", "source", "split", "count"])
        for (pool, label, source, split), cnt in sorted(counts.items()):
            writer.writerow([pool, label, source, split, cnt])

    print("\n=== Counts table (pool / label / source / split) ===")
    by_label: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for (pool, label, source, split), cnt in counts.items():
        by_label[(pool, label)][f"{source}:{split}"] += cnt

    for (pool, label) in sorted(by_label.keys()):
        total = sum(by_label[(pool, label)].values())
        sources = Counter()
        splits = Counter()
        for (p, l, s, sp), cnt in counts.items():
            if (p, l) == (pool, label):
                sources[s] += cnt
                splits[sp] += cnt
        src_str = ", ".join(f"{k}={v}" for k, v in sorted(sources.items()))
        spl_str = ", ".join(f"{k}={v}" for k, v in sorted(splits.items()))
        print(f"  [{pool:<8}] {label:<10} total={total:>4} | sources: {src_str} | splits: {spl_str}")
    return dict(fam_totals)


def make_contact_sheets(records: List[dict], out_dir: Path, per_class: int = 100, seed: int = 42) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    by_group: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in records:
        by_group[(r["pool"], r["label"])].append(r)

    thumb_w, thumb_h = 140, 140
    caption_h = 22
    cols = 10

    for (pool, label), items in sorted(by_group.items()):
        sample = list(items)
        rng.shuffle(sample)
        sample = sample[:per_class]
        rows = (len(sample) + cols - 1) // cols
        canvas_w = cols * thumb_w
        canvas_h = max(1, rows) * (thumb_h + caption_h) + 34
        sheet = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)
        draw.text(
            (8, 8),
            f"{pool} / {label} (showing {len(sample)} of {len(items)}) — list bad IDs in data/excluded.txt",
            fill=(240, 240, 240),
        )
        index_lines = [f"# {pool} / {label} (showing {len(sample)} of {len(items)})"]
        for idx, rec in enumerate(sample):
            r_i, c_i = divmod(idx, cols)
            x0 = c_i * thumb_w
            y0 = 34 + r_i * (thumb_h + caption_h)
            try:
                with Image.open(REPO_ROOT / rec["path"]) as im:
                    im = ImageOps.exif_transpose(im).convert("RGB")
                    im.thumbnail((thumb_w - 4, thumb_h - 4))
                    paste_x = x0 + (thumb_w - im.width) // 2
                    paste_y = y0 + (thumb_h - im.height) // 2
                    sheet.paste(im, (paste_x, paste_y))
            except Exception:
                draw.rectangle([x0 + 2, y0 + 2, x0 + thumb_w - 2, y0 + thumb_h - 2], outline=(255, 0, 0))
            # Index badge (00..99) for exact untruncated lookup in *_index.txt
            draw.rectangle([x0 + 2, y0 + 2, x0 + 24, y0 + 16], fill=(0, 0, 0))
            draw.text((x0 + 5, y0 + 3), f"{idx:02d}", fill=(255, 220, 80))
            short_src = {"rapidata": "rp", "mendeley": "md", "openimages": "oi", "inaturalist": "in"}.get(
                rec["source"], rec["source"][:2]
            )
            tag = f"{idx:02d} {short_src}:{rec['source_id']}"[:22]
            draw.text((x0 + 4, y0 + thumb_h + 3), tag, fill=(210, 210, 210))
            index_lines.append(f"{idx:02d}\t{rec['source']}:{rec['source_id']}\t{rec['path']}")

        safe_label = label.replace(" ", "_")
        out_file = out_dir / f"{pool}_{safe_label}.jpg"
        sheet.save(out_file, format="JPEG", quality=88)
        idx_file = out_dir / f"{pool}_{safe_label}_index.txt"
        idx_file.write_text("\n".join(index_lines) + "\n", encoding="utf-8")

    print(f"\n[done] Contact sheets written to {out_dir.relative_to(REPO_ROOT).as_posix()} ({len(by_group)} files)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build manifest, split, verify leakage, and make contact sheets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-dist", type=int, default=PHASH_HAMMING_THRESHOLD)
    parser.add_argument("--contact-per-class", type=int, default=100)
    parser.add_argument("--skip-contacts", action="store_true")
    args = parser.parse_args(argv)

    excluded = load_excluded(EXCLUDED_PATH)
    print(f"Loaded {len(excluded)} exclusions from {EXCLUDED_PATH.relative_to(REPO_ROOT).as_posix()}")

    print("Scanning and hashing images in data/raw/ ...")
    raw_records, scan_stats = load_raw_records(excluded)
    print(f"Loaded {len(raw_records)} readable images (>= {MIN_SHORT_SIDE}px). Filter stats: {scan_stats}")

    fam_raw = [r for r in raw_records if r["pool"] == "familiar"]
    exp_raw = [r for r in raw_records if r["pool"] == "exposure"]
    tune_raw = [r for r in raw_records if r["pool"] == "tune"]
    sealed_raw = [r for r in raw_records if r["pool"] == "sealed"]

    # 1. Familiar: dedup, drop conflicts, stratified split 70/15/15 seed=42
    fam_split, fam_dups, fam_conf = split_familiar(
        fam_raw, train_frac=0.70, val_frac=0.15, test_frac=0.15, seed=args.seed, max_dist=args.max_dist
    )
    print(f"Familiar: raw={len(fam_raw)} -> kept={len(fam_split)} (dups={len(fam_dups)}, conflicts={len(fam_conf)})")

    # 2. Exposure: dedup internally + drop matches vs familiar
    exp_dedup, exp_dups, exp_conf = deduplicate_and_group(exp_raw, max_dist=args.max_dist)
    exp_kept, exp_xdrop = filter_against_reference(exp_dedup, fam_split, max_dist=args.max_dist)
    for r in exp_kept:
        r["split"] = "exposure"
    print(
        f"Exposure: raw={len(exp_raw)} -> kept={len(exp_kept)} "
        f"(dups={len(exp_dups)}, conflicts={len(exp_conf)}, cross_pool_dropped={len(exp_xdrop)})"
    )

    # 3. Tune: dedup internally + drop matches vs familiar + exposure
    tune_dedup, tune_dups, tune_conf = deduplicate_and_group(tune_raw, max_dist=args.max_dist)
    tune_kept, tune_xdrop = filter_against_reference(tune_dedup, fam_split + exp_kept, max_dist=args.max_dist)
    for r in tune_kept:
        r["split"] = "tune"
    print(
        f"Tune:     raw={len(tune_raw)} -> kept={len(tune_kept)} "
        f"(dups={len(tune_dups)}, conflicts={len(tune_conf)}, cross_pool_dropped={len(tune_xdrop)})"
    )

    # 4. Sealed: dedup internally + drop matches vs familiar + exposure + tune
    sealed_dedup, sealed_dups, sealed_conf = deduplicate_and_group(sealed_raw, max_dist=args.max_dist)
    sealed_kept, sealed_xdrop = filter_against_reference(
        sealed_dedup, fam_split + exp_kept + tune_kept, max_dist=args.max_dist
    )
    for r in sealed_kept:
        r["split"] = "sealed"
    print(
        f"Sealed:   raw={len(sealed_raw)} -> kept={len(sealed_kept)} "
        f"(dups={len(sealed_dups)}, conflicts={len(sealed_conf)}, cross_pool_dropped={len(sealed_xdrop)})"
    )

    all_records = fam_split + exp_kept + tune_kept + sealed_kept

    # Verify zero leakage across all pools and splits!
    print("Running leakage check ...")
    violations = check_leakage(all_records, max_dist=args.max_dist)
    if violations:
        print(f"LEAKAGE DETECTED ({len(violations)} violations):")
        for v in violations[:20]:
            print("  ", v)
        return 2
    print("Leakage check: PASS (0 violations)")

    save_manifest(all_records, MANIFEST_PATH)
    print(f"Wrote {MANIFEST_PATH.relative_to(REPO_ROOT).as_posix()} ({len(all_records)} rows)")

    fam_totals = save_counts(all_records, COUNTS_PATH)
    print(f"Wrote {COUNTS_PATH.relative_to(REPO_ROOT).as_posix()}")

    if not args.skip_contacts:
        make_contact_sheets(all_records, CONTACT_DIR, per_class=args.contact_per_class, seed=args.seed)

    short = [c for c in FAMILIAR_CLASSES if fam_totals.get(c, 0) < MIN_FAMILIAR_PER_CLASS]
    if short:
        print(f"\nWARNING: Familiar classes below {MIN_FAMILIAR_PER_CLASS} images: {short}")
        return 1
    print(f"\nPhase 1 floor check: PASS (all {len(FAMILIAR_CLASSES)} familiar classes >= {MIN_FAMILIAR_PER_CLASS})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
