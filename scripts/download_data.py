"""Download datasets into data/raw/<source>/<class>/ with metadata sidecars.

Sources (PLAN.md section 4.2):
  - rapidata: Rapidata/Animals-10 parquet from Hugging Face (GPL-2.0)
  - mendeley: Five Herbivorous Animal Classes YOLOv8 zip (CC BY 4.0)
  - openimages: Open Images V7 validation+test (and train only if requested)
  - inaturalist: iNaturalist API (CC0, CC BY, CC BY-NC; 1 photo per observation)

All downloaded files are git-ignored under data/raw/ and scratch/downloads/.
Re-running is resumable: already-downloaded archives and images are skipped.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import shutil
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.splits import compute_phash_int, compute_sha1, parse_phash

RAW_ROOT = REPO_ROOT / "data" / "raw"
DL_ROOT = REPO_ROOT / "scratch" / "downloads"
USER_AGENT = "SmallEnoughDatasetBuilder/0.1 (student ML project; respectful rate limits)"
MIN_SHORT_SIDE = 64

# ---------------------------------------------------------------------------
# Targets per source (chosen to reach ~1,000/familiar class, 200-500/other,
# with >= 2 sources per familiar class and balanced iNaturalist/OI presence).
# ---------------------------------------------------------------------------

RAPIDATA_TARGETS: Dict[str, int] = {
    # Familiar
    "cow": 600,
    "sheep": 600,
    "horse": 600,
    "dog": 600,
    "cat": 600,
    "chicken": 600,
    # Exposure
    "elephant": 350,
    "squirrel": 350,
    "butterfly": 350,
    "spider": 350,
}

MENDELEY_TARGETS: Dict[str, int] = {
    # Familiar
    "buffalo": 600,
    "goat": 600,
    "cow": 300,
    "sheep": 300,
    # Tune
    "camel": 300,
}

# Verified Open Images V7 boxable MIDs (oidv7-class-descriptions-boxable.csv).
OI_CLASS_MIDS: Dict[str, str] = {
    "cow": "/m/01xq0k1",      # Cattle
    "goat": "/m/03fwl",       # Goat
    "pig": "/m/068zj",        # Pig
    "sheep": "/m/07bgp",      # Sheep
    "horse": "/m/03k3r",      # Horse
    "dog": "/m/0bt9lr",       # Dog
    "cat": "/m/01yrx",        # Cat
    "chicken": "/m/09b5t",    # Chicken
    "rabbit": "/m/06mf6",     # Rabbit
    "fox": "/m/0306r",        # Fox
    "bear": "/m/01dws",       # Bear
    "zebra": "/m/0898b",      # Zebra
    "deer": "/m/09kx5",       # Deer
    "monkey": "/m/08pbxl",    # Monkey
}
# Sub-labels that belong to the same logical class (do not treat as conflicting).
OI_COMPATIBLE_MIDS: Dict[str, Set[str]] = {
    "cow": {"/m/01xq0k1", "/m/0cnyhnx"},               # Cattle, Bull
    "bear": {"/m/01dws", "/m/01dxs", "/m/0633h"},      # Bear, Brown bear, Polar bear
}
OI_ALL_TARGET_MIDS: Set[str] = set(OI_CLASS_MIDS.values()) | {"/m/0cnyhnx", "/m/01dxs", "/m/0633h"}

OI_TARGETS: Dict[str, int] = {
    # Familiar
    "goat": 500,
    "pig": 500,
    "cow": 350,
    "sheep": 350,
    "horse": 350,
    "dog": 350,
    "cat": 350,
    "chicken": 350,
    # Exposure
    "rabbit": 350,
    # Tune
    "fox": 350,
    "bear": 350,
    "zebra": 350,
    # Sealed
    "deer": 400,
    "monkey": 400,
}

# Verified live iNaturalist taxon IDs (from /v1/taxa probe).
# All queries enforce Evidence of Presence = Organism (term_id=22, term_value_id=24)
# and reject Dead (17=19) or Feather/Scat/Track/Bone/Molt/Egg/Hair (22 in {23,25,26,27,28,30,31}).
INAT_SPECS: Dict[str, dict] = {
    # Familiar (refreshed + pig bumped to reduce class imbalance)
    "buffalo": {"taxon_id": 81925, "target": 400, "extra": {}},          # Bubalus bubalis (411 Organism)
    "pig": {"taxon_id": 324492, "target": 580, "extra": {}},             # Sus scrofa domesticus (634 Organism)
    "goat": {"taxon_id": 123070, "target": 350, "extra": {}},            # Capra hircus
    "cow": {"taxon_id": 74113, "target": 350, "extra": {}},              # Bos taurus
    "sheep": {"taxon_id": 121578, "target": 350, "extra": {}},           # Ovis aries
    "horse": {"taxon_id": 209233, "target": 350, "extra": {}},           # Equus caballus
    "dog": {"taxon_id": 47144, "target": 300, "extra": {}},              # Canis familiaris
    "cat": {"taxon_id": 118552, "target": 300, "extra": {}},             # Felis catus
    "chicken": {"taxon_id": 505478, "target": 350, "extra": {}},         # Gallus gallus domesticus
    # Exposure (top-up rabbit for 2nd source)
    "rabbit": {"taxon_id": 43151, "target": 160, "extra": {}},           # Oryctolagus cuniculus
    # Tune (top-up fox, zebra, bear so all tune classes reach ~350-650 across 2 sources)
    "camel": {"taxon_id": 42232, "target": 350, "extra": {}},            # Camelus (554 Organism)
    "fox": {"taxon_id": 42069, "target": 260, "extra": {}},              # Vulpes vulpes
    "zebra": {"taxon_id": 43335, "target": 310, "extra": {}},            # Equus quagga
    "bear": {"taxon_id": 41637, "target": 170, "extra": {}},             # Ursus
    # Sealed
    "donkey": {"taxon_id": 148030, "target": 400, "extra": {}},          # Equus asinus
    "wild boar": {
        "taxon_id": 42134,
        "target": 400,
        "extra": {"without_taxon_id": 324492, "quality_grade": "research"},
    },  # Sus scrofa excl. domesticus
}
ALLOWED_INAT_LICENCES = {"cc0", "cc-by", "cc-by-nc"}
INAT_BAD_EVIDENCE_VALUES = {23, 25, 26, 27, 28, 30, 31}  # Feather, Scat, Track, Bone, Molt, Egg, Hair


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def download_file(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} already exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"  [download] {label or dest.name} <- {url}")
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        last_pct = -1
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total > 0:
                pct = int(done * 100 / total)
                if pct >= last_pct + 20:
                    print(f"    {pct}% ({done / 1e6:.1f} / {total / 1e6:.1f} MB)")
                    last_pct = pct
    tmp.replace(dest)
    print(f"  [done] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def fetch_bytes(url: str, timeout: int = 25, retries: int = 2) -> Optional[bytes]:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return None
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
        except Exception:
            if attempt < retries:
                time.sleep(1.0 * (attempt + 1))
    return None


def validate_image_bytes(data: bytes) -> Optional[Tuple[int, int, Image.Image]]:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
        w, h = img.size
        if min(w, h) < MIN_SHORT_SIDE:
            return None
        return w, h, img
    except Exception:
        return None


def write_meta_jsonl(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_meta_jsonl(path: Path) -> List[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


# ---------------------------------------------------------------------------
# 1. Rapidata/Animals-10
# ---------------------------------------------------------------------------

def download_rapidata(seed: int = 42) -> None:
    print("\n=== Downloading Rapidata/Animals-10 ===")
    import pyarrow.parquet as pq

    parquet_url = (
        "https://huggingface.co/datasets/Rapidata/Animals-10/resolve/main/"
        "data/train-00000-of-00001.parquet"
    )
    parquet_path = download_file(parquet_url, DL_ROOT / "rapidata_animals10.parquet", "Animals-10 parquet")

    meta_path = RAW_ROOT / "rapidata" / "_meta.jsonl"
    existing = load_meta_jsonl(meta_path)
    if existing and all(
        sum(1 for r in existing if r["label"] == cls) >= min(cap, 100)
        for cls, cap in RAPIDATA_TARGETS.items()
    ):
        counts = defaultdict(int)
        for r in existing:
            counts[r["label"]] += 1
        print("  [skip] rapidata already extracted:", dict(sorted(counts.items())))
        return

    pf = pq.ParquetFile(parquet_path)
    hf_meta_raw = pf.schema_arrow.metadata.get(b"huggingface", b"{}")
    hf_meta = json.loads(hf_meta_raw.decode("utf-8"))
    class_names = hf_meta["info"]["features"]["label"]["names"]
    print("  parquet class names:", class_names)

    # First pass: collect row indices per class so we sample deterministically.
    labels_table = pf.read(columns=["label"])
    label_vals = labels_table.column("label").to_pylist()
    idxs_by_class: Dict[str, List[int]] = defaultdict(list)
    for i, lbl_id in enumerate(label_vals):
        cls = class_names[int(lbl_id)].strip().lower()
        if cls in RAPIDATA_TARGETS:
            idxs_by_class[cls].append(i)

    rng = random.Random(seed)
    selected: Dict[int, Tuple[str, int]] = {}
    for cls, cap in RAPIDATA_TARGETS.items():
        idxs = list(idxs_by_class.get(cls, []))
        rng.shuffle(idxs)
        # Take slightly more than cap to absorb any <64 px or corrupt entries.
        for pos, row_idx in enumerate(idxs[: cap + 60]):
            selected[row_idx] = (cls, pos)

    saved_counts: Dict[str, int] = defaultdict(int)
    meta_rows: List[dict] = []
    # Keep deterministic ordering by writing in shuffled order per class via collected buffers?
    # Streaming row-by-row checks cap cleanly.
    global_idx = 0
    for batch in pf.iter_batches(batch_size=512, columns=["image", "label"]):
        img_col = batch.column("image")
        for b_i in range(len(batch)):
            if global_idx in selected:
                cls, _ = selected[global_idx]
                if saved_counts[cls] < RAPIDATA_TARGETS[cls]:
                    cell = img_col[b_i].as_py()
                    raw_bytes = cell.get("bytes") if isinstance(cell, dict) else None
                    if raw_bytes:
                        validated = validate_image_bytes(raw_bytes)
                        if validated is not None:
                            out_dir = RAW_ROOT / "rapidata" / cls
                            out_dir.mkdir(parents=True, exist_ok=True)
                            out_file = out_dir / f"rapidata_{global_idx:05d}.jpg"
                            _, _, im = validated
                            if im.format == "JPEG" and im.mode == "RGB":
                                out_file.write_bytes(raw_bytes)
                            else:
                                im.convert("RGB").save(out_file, format="JPEG", quality=95)
                            saved_counts[cls] += 1
                            meta_rows.append(
                                {
                                    "path": out_file.relative_to(REPO_ROOT).as_posix(),
                                    "label": cls,
                                    "source": "rapidata",
                                    "source_id": f"row_{global_idx}",
                                    "url": "https://huggingface.co/datasets/Rapidata/Animals-10",
                                    "licence": "GPL-2.0",
                                    "attribution": "Rapidata/Animals-10 (crowd-cleaned Animals-10)",
                                }
                            )
            global_idx += 1

    write_meta_jsonl(meta_path, meta_rows)
    print("  [done] rapidata saved counts:", dict(sorted(saved_counts.items())))


# ---------------------------------------------------------------------------
# 2. Mendeley Five Herbivorous Animal Classes (CC BY 4.0)
# ---------------------------------------------------------------------------

def download_mendeley(seed: int = 42) -> None:
    print("\n=== Downloading Mendeley Five Herbivores (fwm6z9tv3f) ===")
    meta_path = RAW_ROOT / "mendeley" / "_meta.jsonl"
    existing = load_meta_jsonl(meta_path)
    if existing:
        counts = defaultdict(int)
        for r in existing:
            counts[r["label"]] += 1
        print("  [skip] mendeley already extracted:", dict(sorted(counts.items())))
        return

    api_url = "https://data.mendeley.com/public-api/datasets/fwm6z9tv3f"
    req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        info = json.loads(resp.read().decode("utf-8"))

    zip_entry = None
    for f in info.get("files", []):
        if f.get("filename", "").lower().endswith(".zip"):
            zip_entry = f
            break
    if zip_entry is None:
        raise RuntimeError("Could not find YOLOv8 zip file in Mendeley dataset metadata.")

    dl_url = zip_entry.get("content_details", {}).get("download_url")
    if not dl_url:
        file_id = zip_entry["id"]
        dl_url = f"https://data.mendeley.com/public-api/datasets/fwm6z9tv3f/files/{file_id}/file_downloaded"

    zip_path = download_file(dl_url, DL_ROOT / "mendeley_herbivores.zip", zip_entry["filename"])

    extract_dir = DL_ROOT / "mendeley_extracted"
    if not list(extract_dir.rglob("data.yaml")):
        print("  [extract] unzipping Mendeley archive...")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)

    # Parse data.yaml class names (lightweight parser — no pyyaml dependency needed).
    yaml_path = next(extract_dir.rglob("data.yaml"))
    dataset_root = yaml_path.parent
    yaml_text = yaml_path.read_text(encoding="utf-8")
    names: List[str] = []
    for ln in yaml_text.splitlines():
        s = ln.strip()
        if s.startswith("names:"):
            rhs = s.split(":", 1)[1].strip()
            if rhs.startswith("[") and rhs.endswith("]"):
                names = [x.strip().strip("'\"") for x in rhs[1:-1].split(",")]
                break
    if not names:
        # Block list fallback
        in_names = False
        for ln in yaml_text.splitlines():
            s = ln.strip()
            if s == "names:":
                in_names = True
                continue
            if in_names:
                if s.startswith("- "):
                    names.append(s[2:].strip().strip("'\""))
                elif s and not s.startswith("#"):
                    break
    print("  Mendeley data.yaml classes:", names)

    raw_totals: Dict[str, int] = defaultdict(int)
    single_box_candidates: Dict[str, List[Tuple[Path, str]]] = defaultdict(list)

    for split_name in ("train", "valid", "test"):
        img_dir = dataset_root / split_name / "images"
        lbl_dir = dataset_root / split_name / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            continue
        for lbl_file in sorted(lbl_dir.glob("*.txt")):
            lines = [ln.strip() for ln in lbl_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                continue
            cls_ids = set()
            max_area = 0.0
            for ln in lines:
                parts = ln.split()
                if len(parts) < 5:
                    continue
                cid = int(float(parts[0]))
                w, h = float(parts[3]), float(parts[4])
                cls_ids.add(cid)
                max_area = max(max_area, w * h)
            if len(cls_ids) != 1:
                continue
            cid = next(iter(cls_ids))
            if cid < 0 or cid >= len(names):
                continue
            cls = names[cid].strip().lower()
            raw_totals[cls] += 1
            if max_area < 0.10:
                continue
            # Find matching image
            img_path = None
            for ext in (".jpg", ".jpeg", ".png", ".webp", ".JPG", ".PNG"):
                cand = img_dir / (lbl_file.stem + ext)
                if cand.exists():
                    img_path = cand
                    break
            if img_path is not None and cls in MENDELEY_TARGETS:
                single_box_candidates[cls].append((img_path, f"{split_name}_{lbl_file.stem}"))

    print("  Mendeley raw single-class counts:", dict(sorted(raw_totals.items())))
    print("  Mendeley box>=10% counts:", {k: len(v) for k, v in sorted(single_box_candidates.items())})

    # Audit duplicates BEFORE capping so pre-augmented copies don't crowd out unique photos!
    rng = random.Random(seed)
    meta_rows: List[dict] = []
    saved_counts: Dict[str, int] = defaultdict(int)
    dup_stats: Dict[str, int] = defaultdict(int)
    for cls, cap in MENDELEY_TARGETS.items():
        cands = list(single_box_candidates.get(cls, []))
        # Also note Roboflow often names augmented files with `.rf.<hash>` sharing the base stem!
        # Deduplicate by SHA-1 AND pHash (Hamming <= 4) before capping.
        rng.shuffle(cands)
        seen_sha: Set[str] = set()
        seen_phashes: List[int] = []
        # Also group by base name before `.rf.` to avoid taking flipped/augmented variants first!
        seen_rf_bases: Set[str] = set()
        for img_path, sid in cands:
            if saved_counts[cls] >= cap:
                break
            rf_base = img_path.name.split(".rf.")[0] if ".rf." in img_path.name else img_path.stem
            if rf_base in seen_rf_bases:
                dup_stats[cls] += 1
                continue
            sha = compute_sha1(img_path)
            if sha in seen_sha:
                dup_stats[cls] += 1
                continue
            data = img_path.read_bytes()
            validated = validate_image_bytes(data)
            if validated is None:
                continue
            _, _, im = validated
            ph = compute_phash_int(im)
            if any((ph ^ old).bit_count() <= 4 for old in seen_phashes):
                dup_stats[cls] += 1
                continue
            seen_rf_bases.add(rf_base)
            seen_sha.add(sha)
            seen_phashes.append(ph)

            out_dir = RAW_ROOT / "mendeley" / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"mendeley_{saved_counts[cls]:05d}.jpg"
            if im.format == "JPEG" and im.mode == "RGB":
                out_file.write_bytes(data)
            else:
                im.convert("RGB").save(out_file, format="JPEG", quality=95)
            saved_counts[cls] += 1
            meta_rows.append(
                {
                    "path": out_file.relative_to(REPO_ROOT).as_posix(),
                    "label": cls,
                    "source": "mendeley",
                    "source_id": sid,
                    "url": "https://data.mendeley.com/datasets/fwm6z9tv3f/1",
                    "licence": "CC BY 4.0",
                    "attribution": "Jhatial, Shaikh & Arain (2025), DOI:10.17632/fwm6z9tv3f.1",
                }
            )

    write_meta_jsonl(meta_path, meta_rows)
    print("  [done] mendeley unique saved:", dict(sorted(saved_counts.items())))
    print("  [audit] mendeley pre-cap duplicates skipped (rf_base/sha1/phash<=4):", dict(sorted(dup_stats.items())))


# ---------------------------------------------------------------------------
# 3. Open Images V7 (validation + test bbox CSVs -> S3 unsigned downloads)
# ---------------------------------------------------------------------------

def _oi_parse_split(
    split_name: str,
    bbox_csv: Path,
    img_meta_csv: Path,
) -> Dict[str, List[dict]]:
    # Group boxes by image_id for any target MID.
    img_mids: Dict[str, Set[str]] = defaultdict(set)
    img_max_area: Dict[Tuple[str, str], float] = defaultdict(float)
    depiction_imgs: Set[str] = set()

    print(f"  [parse] {bbox_csv.name} ...")
    with bbox_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = row["LabelName"]
            if mid not in OI_ALL_TARGET_MIDS:
                continue
            iid = row["ImageID"]
            if row.get("IsDepiction") == "1":
                depiction_imgs.add(iid)
                continue
            img_mids[iid].add(mid)
            area = (float(row["XMax"]) - float(row["XMin"])) * (float(row["YMax"]) - float(row["YMin"]))
            if row.get("IsGroupOf") != "1":
                if area > img_max_area[(iid, mid)]:
                    img_max_area[(iid, mid)] = area

    # Filter to images with exactly one logical target animal class and non-group box >= 0.10.
    chosen_class: Dict[str, str] = {}
    mid_to_cls = {v: k for k, v in OI_CLASS_MIDS.items()}
    for iid, mids in img_mids.items():
        if iid in depiction_imgs:
            continue
        # Map compatible sub-labels (e.g., Cattle + Bull -> cow; Bear + Brown bear -> bear)
        matched_classes: Set[str] = set()
        for mid in mids:
            if mid in mid_to_cls:
                matched_classes.add(mid_to_cls[mid])
            else:
                for cls_k, compat in OI_COMPATIBLE_MIDS.items():
                    if mid in compat:
                        matched_classes.add(cls_k)
        if len(matched_classes) != 1:
            continue
        cls = next(iter(matched_classes))
        compat_mids = OI_COMPATIBLE_MIDS.get(cls, {OI_CLASS_MIDS[cls]})
        best_area = max((img_max_area.get((iid, m), 0.0) for m in compat_mids), default=0.0)
        if best_area >= 0.10:
            chosen_class[iid] = cls

    print(f"  [parse] {split_name} single-class box>=10% candidates: {len(chosen_class)}")

    # Attach metadata (URL, licence, author) from images-with-rotation CSV.
    candidates: Dict[str, List[dict]] = defaultdict(list)
    with img_meta_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            iid = row["ImageID"]
            if iid not in chosen_class:
                continue
            cls = chosen_class[iid]
            candidates[cls].append(
                {
                    "split": split_name,
                    "image_id": iid,
                    "label": cls,
                    "original_url": row.get("OriginalURL", ""),
                    "licence": row.get("License", "https://creativecommons.org/licenses/by/2.0/"),
                    "author": row.get("Author", ""),
                }
            )
    return candidates


def download_openimages(seed: int = 42, include_train: bool = False) -> None:
    print("\n=== Downloading Open Images V7 ===")
    val_bbox = download_file(
        "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
        DL_ROOT / "oi_val_bbox.csv",
        "OI val bbox CSV",
    )
    test_bbox = download_file(
        "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
        DL_ROOT / "oi_test_bbox.csv",
        "OI test bbox CSV",
    )
    val_meta = download_file(
        "https://storage.googleapis.com/openimages/2018_04/validation/validation-images-with-rotation.csv",
        DL_ROOT / "oi_val_images.csv",
        "OI val images CSV",
    )
    test_meta = download_file(
        "https://storage.googleapis.com/openimages/2018_04/test/test-images-with-rotation.csv",
        DL_ROOT / "oi_test_images.csv",
        "OI test images CSV",
    )

    candidates: Dict[str, List[dict]] = defaultdict(list)
    for split_name, b_csv, m_csv in (
        ("validation", val_bbox, val_meta),
        ("test", test_bbox, test_meta),
    ):
        part = _oi_parse_split(split_name, b_csv, m_csv)
        for cls, rows in part.items():
            candidates[cls].extend(rows)

    print("  OI val+test filtered counts:")
    short_classes = []
    for cls, cap in sorted(OI_TARGETS.items()):
        cnt = len(candidates.get(cls, []))
        flag = " [SHORT]" if cnt < min(cap, 200) else ""
        print(f"    {cls:<10}: {cnt:>5} / target {cap}{flag}")
        if cnt < min(cap, 200):
            short_classes.append(cls)

    if include_train and short_classes:
        print(f"  --include-train enabled; fetching train CSVs for short classes: {short_classes}")
        tr_bbox = download_file(
            "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
            DL_ROOT / "oi_train_bbox.csv",
            "OI train bbox CSV (2.26 GB)",
        )
        tr_meta = download_file(
            "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
            DL_ROOT / "oi_train_images.csv",
            "OI train images CSV (638 MB)",
        )
        tr_part = _oi_parse_split("train", tr_bbox, tr_meta)
        for cls in short_classes:
            candidates[cls].extend(tr_part.get(cls, []))

    meta_path = RAW_ROOT / "openimages" / "_meta.jsonl"
    existing_rows = load_meta_jsonl(meta_path)
    existing_ids = {r["source_id"] for r in existing_rows}
    saved_counts: Dict[str, int] = defaultdict(int)
    for r in existing_rows:
        if (REPO_ROOT / r["path"]).exists():
            saved_counts[r["label"]] += 1

    rng = random.Random(seed)
    meta_rows = list(existing_rows)

    def _fetch_one(item: dict) -> Optional[dict]:
        iid = item["image_id"]
        cls = item["label"]
        split_name = item["split"]
        out_dir = RAW_ROOT / "openimages" / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"oi_{iid}.jpg"
        if not out_file.exists():
            s3_url = f"https://open-images-dataset.s3.amazonaws.com/{split_name}/{iid}.jpg"
            raw = fetch_bytes(s3_url, timeout=20, retries=2)
            if raw is None:
                return None
            validated = validate_image_bytes(raw)
            if validated is None:
                return None
            _, _, im = validated
            if im.format == "JPEG" and im.mode == "RGB":
                out_file.write_bytes(raw)
            else:
                im.convert("RGB").save(out_file, format="JPEG", quality=95)
        return {
            "path": out_file.relative_to(REPO_ROOT).as_posix(),
            "label": cls,
            "source": "openimages",
            "source_id": f"{split_name}_{iid}",
            "url": item["original_url"] or f"https://open-images-dataset.s3.amazonaws.com/{split_name}/{iid}.jpg",
            "licence": "CC BY 2.0 (listed; verify per image)" if "by/2.0" in item["licence"] else item["licence"],
            "attribution": item["author"] or "Open Images V7 contributor",
        }

    for cls, cap in sorted(OI_TARGETS.items()):
        need = cap - saved_counts[cls]
        if need <= 0:
            print(f"  [skip] openimages/{cls} already has {saved_counts[cls]}/{cap}")
            continue
        cands = [c for c in candidates.get(cls, []) if f"{c['split']}_{c['image_id']}" not in existing_ids]
        rng.shuffle(cands)
        pool_try = cands[: need + 80]
        got = 0
        with ThreadPoolExecutor(max_workers=8) as ex:
            futures = [ex.submit(_fetch_one, item) for item in pool_try]
            for fut in as_completed(futures):
                if got >= need:
                    break
                res = fut.result()
                if res is not None:
                    meta_rows.append(res)
                    existing_ids.add(res["source_id"])
                    saved_counts[cls] += 1
                    got += 1
        print(f"  [done] openimages/{cls}: +{got} -> total {saved_counts[cls]}/{cap}")

    write_meta_jsonl(meta_path, meta_rows)


# ---------------------------------------------------------------------------
# 4. iNaturalist API (CC0, CC BY, CC BY-NC; 1 photo per observation)
# ---------------------------------------------------------------------------

def _inat_is_living_organism(obs: dict) -> bool:
    """Ensure observation is annotated Organism (22=24) and NOT Dead (17=19) or non-organism sign."""
    has_organism = False
    for ann in obs.get("annotations") or []:
        tid = ann.get("controlled_attribute_id")
        vid = ann.get("controlled_value_id")
        if tid == 17 and vid == 19:  # Dead
            return False
        if tid == 22:
            if vid in INAT_BAD_EVIDENCE_VALUES:
                return False
            if vid == 24:
                has_organism = True
    return has_organism


def download_inat(seed: int = 42, refresh: bool = False) -> None:
    print("\n=== Downloading iNaturalist API photos (Organism only, rejecting Dead/Bone/Scat/Track) ===")
    inat_root = RAW_ROOT / "inaturalist"
    if refresh and inat_root.exists():
        print("  [refresh] Clearing previous data/raw/inaturalist/ so no old bone/scat/dead photos remain...")
        shutil.rmtree(inat_root)
    meta_path = inat_root / "_meta.jsonl"
    existing_rows = load_meta_jsonl(meta_path)
    existing_ids = {r["source_id"] for r in existing_rows}
    saved_counts: Dict[str, int] = defaultdict(int)
    for r in existing_rows:
        if (REPO_ROOT / r["path"]).exists():
            saved_counts[r["label"]] += 1

    meta_rows = list(existing_rows)

    for cls, spec in INAT_SPECS.items():
        cap = spec["target"]
        need = cap - saved_counts[cls]
        if need <= 0:
            print(f"  [skip] inaturalist/{cls} already has {saved_counts[cls]}/{cap}")
            continue

        print(f"  [query] inaturalist/{cls} (taxon {spec['taxon_id']}, need {need}) ...")
        obs_items: List[dict] = []
        rejected_dead_or_sign = 0
        # Deterministic pagination with order_by=id so reruns match cleanly.
        page = 1
        max_pages = 10
        while len(obs_items) < need + 160 and page <= max_pages:
            params = {
                "taxon_id": spec["taxon_id"],
                "photos": "true",
                "photo_license": "cc0,cc-by,cc-by-nc",
                "term_id": 22,
                "term_value_id": 24,  # Evidence of Presence = Organism
                "per_page": 200,
                "page": page,
                "order": "desc",
                "order_by": "id",
            }
            params.update(spec.get("extra", {}))
            url = "https://api.inaturalist.org/v1/observations?" + urllib.parse.urlencode(params)
            raw = fetch_bytes(url, timeout=30, retries=2)
            time.sleep(0.6)
            if raw is None:
                print(f"    API error on page {page}, stopping query for {cls}")
                break
            results = json.loads(raw.decode("utf-8")).get("results", [])
            if not results:
                break
            for obs in results:
                if not _inat_is_living_organism(obs):
                    rejected_dead_or_sign += 1
                    continue
                oid = str(obs["id"])
                if f"obs_{oid}" in existing_ids:
                    continue
                photos = obs.get("photos") or []
                chosen_photo = None
                for ph in photos:
                    lic = (ph.get("license_code") or "").lower()
                    if lic in ALLOWED_INAT_LICENCES and ph.get("url"):
                        chosen_photo = ph
                        break
                if chosen_photo is None:
                    continue
                # Switch square.jpg/small.jpg -> medium.jpg (<=500px, fast and clean for 128x128).
                photo_url = chosen_photo["url"].replace("/square.", "/medium.").replace("/small.", "/medium.")
                obs_items.append(
                    {
                        "obs_id": oid,
                        "photo_url": photo_url,
                        "obs_url": obs.get("uri") or f"https://www.inaturalist.org/observations/{oid}",
                        "licence": (chosen_photo.get("license_code") or "").upper(),
                        "attribution": chosen_photo.get("attribution") or "iNaturalist observer",
                    }
                )
            page += 1
        if rejected_dead_or_sign:
            print(f"    rejected {rejected_dead_or_sign} Dead/non-organism observations")

        # Shuffle with fixed seed so we don't bias toward one day's uploads.
        rng = random.Random(f"{seed}:{cls}")
        rng.shuffle(obs_items)

        out_dir = RAW_ROOT / "inaturalist" / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        got = 0

        def _fetch_inat(item: dict) -> Optional[dict]:
            out_file = out_dir / f"inat_{item['obs_id']}.jpg"
            if not out_file.exists():
                raw_img = fetch_bytes(item["photo_url"], timeout=20, retries=2)
                if raw_img is None:
                    return None
                validated = validate_image_bytes(raw_img)
                if validated is None:
                    return None
                _, _, im = validated
                if im.format == "JPEG" and im.mode == "RGB":
                    out_file.write_bytes(raw_img)
                else:
                    im.convert("RGB").save(out_file, format="JPEG", quality=95)
            return {
                "path": out_file.relative_to(REPO_ROOT).as_posix(),
                "label": cls,
                "source": "inaturalist",
                "source_id": f"obs_{item['obs_id']}",
                "url": item["obs_url"],
                "licence": item["licence"],
                "attribution": item["attribution"],
            }

        with ThreadPoolExecutor(max_workers=6) as ex:
            futures = [ex.submit(_fetch_inat, item) for item in obs_items[: need + 80]]
            for fut in as_completed(futures):
                if got >= need:
                    break
                res = fut.result()
                if res is not None:
                    meta_rows.append(res)
                    existing_ids.add(res["source_id"])
                    saved_counts[cls] += 1
                    got += 1

        write_meta_jsonl(meta_path, meta_rows)
        print(f"  [done] inaturalist/{cls}: +{got} -> total {saved_counts[cls]}/{cap}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download PLAN.md Phase 1 datasets.")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=["rapidata", "mendeley", "openimages", "inaturalist"],
        choices=["rapidata", "mendeley", "openimages", "inaturalist"],
    )
    parser.add_argument("--oi-include-train", action="store_true", help="Download OI train CSVs if val+test is short.")
    parser.add_argument("--refresh-inat", action="store_true", help="Clear and re-download iNaturalist with Organism filter.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if "rapidata" in args.sources:
        download_rapidata(seed=args.seed)
    if "mendeley" in args.sources:
        download_mendeley(seed=args.seed)
    if "openimages" in args.sources:
        download_openimages(seed=args.seed, include_train=args.oi_include_train)
    if "inaturalist" in args.sources:
        download_inat(seed=args.seed, refresh=args.refresh_inat)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
