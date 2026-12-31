"""Reconstruct the EXACT locked images listed in data/manifest.csv (for Colab / Kaggle GPU).

Unlike scripts/download_data.py (which discovered images initially), this script downloads
ONLY the exact rows already committed in data/manifest.csv so splits and SHA-1 hashes never
drift. By default it skips 'test' and 'sealed' rows for safe Phase 3 training on cloud GPUs.

Usage:
    python scripts/fetch_from_manifest.py
    python scripts/fetch_from_manifest.py --include-test --include-sealed  # only when needed locally
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "data" / "manifest.csv"
DL_ROOT = REPO_ROOT / "scratch" / "downloads"
USER_AGENT = "SmallEnoughManifestFetcher/0.1 (student ML project)"


def _download_file(url: str, dest: Path, label: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name} exists ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"  [download] {label or dest.name}")
    with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"  [done] {dest.name} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def _fetch_bytes(url: str, timeout: int = 25, retries: int = 2) -> Optional[bytes]:
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return None
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
        except Exception:
            if attempt < retries:
                time.sleep(0.8 * (attempt + 1))
    return None


def _save_jpeg_from_bytes(raw: bytes, dst: Path) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        im = Image.open(io.BytesIO(raw))
        im.load()
        if im.format == "JPEG" and im.mode == "RGB":
            dst.write_bytes(raw)
        else:
            im.convert("RGB").save(dst, format="JPEG", quality=95)
        return True
    except Exception:
        return False


def _sha1_file(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_rapidata(rows: List[dict]) -> int:
    missing = [r for r in rows if not (REPO_ROOT / r["path"]).exists()]
    if not missing:
        print(f"  [skip] rapidata: all {len(rows)} files present")
        return 0
    import pyarrow.parquet as pq

    parquet_url = (
        "https://huggingface.co/datasets/Rapidata/Animals-10/resolve/main/"
        "data/train-00000-of-00001.parquet"
    )
    pq_path = _download_file(parquet_url, DL_ROOT / "rapidata_animals10.parquet", "Animals-10 parquet")
    want: Dict[int, dict] = {int(r["source_id"].split("_", 1)[1]): r for r in missing}
    pf = pq.ParquetFile(pq_path)
    got = 0
    gidx = 0
    for batch in pf.iter_batches(batch_size=512, columns=["image"]):
        img_col = batch.column("image")
        for i in range(len(batch)):
            if gidx in want:
                cell = img_col[i].as_py()
                raw = cell.get("bytes") if isinstance(cell, dict) else None
                if raw and _save_jpeg_from_bytes(raw, REPO_ROOT / want[gidx]["path"]):
                    got += 1
            gidx += 1
    print(f"  [done] rapidata: fetched {got}/{len(missing)}")
    return len(missing) - got


def fetch_mendeley(rows: List[dict]) -> int:
    missing = [r for r in rows if not (REPO_ROOT / r["path"]).exists()]
    if not missing:
        print(f"  [skip] mendeley: all {len(rows)} files present")
        return 0
    api_url = "https://data.mendeley.com/public-api/datasets/fwm6z9tv3f"
    info = json.loads(_fetch_bytes(api_url, timeout=30).decode("utf-8"))  # type: ignore[union-attr]
    zip_entry = next(f for f in info["files"] if f.get("filename", "").lower().endswith(".zip"))
    dl_url = zip_entry.get("content_details", {}).get("download_url") or (
        f"https://data.mendeley.com/public-api/datasets/fwm6z9tv3f/files/{zip_entry['id']}/file_downloaded"
    )
    zip_path = _download_file(dl_url, DL_ROOT / "mendeley_herbivores.zip", zip_entry["filename"])

    # Map "{split}_{stem}" -> manifest row
    want: Dict[str, dict] = {r["source_id"]: r for r in missing}
    got = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            p = Path(member)
            if p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
                continue
            parts = p.parts
            split_name = next((s for s in parts if s in ("train", "valid", "test")), None)
            if split_name is None:
                continue
            key = f"{split_name}_{p.stem}"
            if key in want:
                raw = zf.read(member)
                if _save_jpeg_from_bytes(raw, REPO_ROOT / want[key]["path"]):
                    got += 1
                    want.pop(key)
    print(f"  [done] mendeley: fetched {got}/{len(missing)}")
    return len(missing) - got


def fetch_openimages(rows: List[dict], workers: int = 12) -> int:
    missing = [r for r in rows if not (REPO_ROOT / r["path"]).exists()]
    if not missing:
        print(f"  [skip] openimages: all {len(rows)} files present")
        return 0

    def _one(r: dict) -> bool:
        split_name, image_id = r["source_id"].split("_", 1)
        url = f"https://open-images-dataset.s3.amazonaws.com/{split_name}/{image_id}.jpg"
        raw = _fetch_bytes(url, timeout=25, retries=2)
        return bool(raw and _save_jpeg_from_bytes(raw, REPO_ROOT / r["path"]))

    got = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for ok in ex.map(_one, missing):
            if ok:
                got += 1
    print(f"  [done] openimages: fetched {got}/{len(missing)}")
    return len(missing) - got


def fetch_inaturalist(rows: List[dict], workers: int = 8) -> int:
    missing = [r for r in rows if not (REPO_ROOT / r["path"]).exists()]
    if not missing:
        print(f"  [skip] inaturalist: all {len(rows)} files present")
        return 0

    id_to_row = {r["source_id"].split("_", 1)[1]: r for r in missing}
    obs_ids = sorted(id_to_row.keys())
    photo_tasks: List[tuple[str, dict]] = []

    # Batch-resolve photo URLs by exact observation IDs (30 per request).
    for start in range(0, len(obs_ids), 30):
        chunk = obs_ids[start : start + 30]
        api_url = f"https://api.inaturalist.org/v1/observations/{','.join(chunk)}"
        raw = _fetch_bytes(api_url, timeout=30, retries=2)
        time.sleep(0.35)
        if not raw:
            continue
        for obs in json.loads(raw.decode("utf-8")).get("results", []):
            oid = str(obs["id"])
            if oid not in id_to_row:
                continue
            photos = obs.get("photos") or []
            chosen = next(
                (ph for ph in photos if (ph.get("license_code") or "").lower() in ("cc0", "cc-by", "cc-by-nc") and ph.get("url")),
                None,
            )
            if chosen is None:
                continue
            p_url = chosen["url"].replace("/square.", "/medium.").replace("/small.", "/medium.")
            photo_tasks.append((p_url, id_to_row[oid]))

    def _one(task: tuple[str, dict]) -> bool:
        p_url, r = task
        raw = _fetch_bytes(p_url, timeout=25, retries=2)
        return bool(raw and _save_jpeg_from_bytes(raw, REPO_ROOT / r["path"]))

    got = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, t) for t in photo_tasks]
        for fut in as_completed(futs):
            if fut.result():
                got += 1
    print(f"  [done] inaturalist: fetched {got}/{len(missing)} (resolved {len(photo_tasks)} URLs)")
    return len(missing) - got


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch exact images listed in data/manifest.csv.")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--include-test", action="store_true")
    parser.add_argument("--include-sealed", action="store_true")
    parser.add_argument("--verify-sha1", action="store_true")
    args = parser.parse_args(argv)

    with args.manifest.open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))

    rows = []
    for r in all_rows:
        if r["pool"] == "sealed" and not args.include_sealed:
            continue
        if r["split"] == "test" and not args.include_test:
            continue
        rows.append(r)

    by_src: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)

    print(f"Reconstructing {len(rows)} manifest images (test={args.include_test}, sealed={args.include_sealed})...")
    miss_total = 0
    if "rapidata" in by_src:
        miss_total += fetch_rapidata(by_src["rapidata"])
    if "mendeley" in by_src:
        miss_total += fetch_mendeley(by_src["mendeley"])
    if "openimages" in by_src:
        miss_total += fetch_openimages(by_src["openimages"])
    if "inaturalist" in by_src:
        miss_total += fetch_inaturalist(by_src["inaturalist"])

    if args.verify_sha1:
        bad = 0
        for r in rows:
            p = REPO_ROOT / r["path"]
            if p.exists() and _sha1_file(p) != r["sha1"]:
                bad += 1
        print(f"SHA-1 verification: {len(rows) - bad - miss_total} exact match, {bad} mismatch, {miss_total} missing")
    else:
        print(f"Done. Missing files: {miss_total}")

    return 0 if miss_total == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
