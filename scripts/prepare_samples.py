"""Pick 4 CC0/CC-BY familiar/val sample images (NO sealed or test images) and write samples/README.md."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST = REPO_ROOT / "data" / "manifest.csv"
SAMPLES_DIR = REPO_ROOT / "samples"
TARGET_CLASSES = ("cow", "dog", "chicken", "pig")


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    picked = []
    for cls in TARGET_CLASSES:
        candidates = [
            r
            for r in rows
            if r["pool"] == "familiar"
            and r["split"] == "val"
            and r["label"] == cls
            and r["source"] == "inaturalist"
            and r["licence"] in ("CC0", "CC-BY")
        ]
        if not candidates:
            candidates = [
                r
                for r in rows
                if r["pool"] == "familiar"
                and r["split"] == "val"
                and r["label"] == cls
                and r["source"] == "inaturalist"
            ]
        candidates.sort(key=lambda r: (0 if r["licence"] == "CC0" else 1, r["path"]))
        if not candidates:
            raise RuntimeError(f"No sample candidate found for {cls}")
        chosen = candidates[0]
        dst = SAMPLES_DIR / f"{cls}.jpg"
        shutil.copy2(REPO_ROOT / chosen["path"], dst)
        picked.append((dst.name, chosen))

    lines = [
        "# Sample Images",
        "",
        "Small CC-licensed sample images from the **familiar validation** split (never test or sealed) for quick `inference.py` smoke testing.",
        "",
        "| File | Class | Source | Licence | Attribution | URL |",
        "|---|---|---|---|---|---|",
    ]
    for fname, r in picked:
        attr = r["attribution"].replace("|", "/")
        lines.append(f"| `{fname}` | `{r['label']}` | `{r['source']}` | {r['licence']} | {attr} | {r['url']} |")

    (SAMPLES_DIR / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Prepared {len(picked)} sample images in samples/")


if __name__ == "__main__":
    main()
