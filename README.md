# Small enough

An open-set farm-animal classifier for an offline battery-powered camera (CodeChef-VIT AI/ML Recruitment 2027, Task 2).
**Familiar animal → `skip`; unfamiliar or unsure (including errors/NaNs) → `record`.**

> **Status (Phase 2 baseline — provisional):** Baseline CNN (`A0`, seed 42) trained, exported to ONNX, and verified offline. Experiments `A1`–`C1`, model freeze, and the single sealed final evaluation (`scripts/final_eval.py`) have **not** been run yet. No familiar-test or sealed numbers are reported here.

![Familiar training samples](results/dataset_preview.jpg)

## Provisional Results (`results/runs.csv` & `results/a0_seed42_summary.json`)

| Run | Model | Params* | FP32 MiB | MACs | CPU ms (mean)** | Val Acc | Val Macro F1 | Night-Val Macro F1 | Best Score | Tune AUROC | Tune Miss@10% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `A0` (seed 42) | `baseline_cnn` | 394,921 | 1.51 | 63,113,472 | 4.22 | 0.4882 | 0.4877 | 0.2367 | `cosine` | 0.6632 | 0.7942 |

\* `cosine` scoring stores `9 × 256 = 2,304` frozen class-mean features in `models/decision.json` and `models/final.pt`, giving **397,225** total parameters (well under the 1,000,000 limit). Provisional `models/final.onnx` is **1,582,812 bytes (1.51 MiB)** with PyTorch–ONNX max logit diff **`2.86e-06`**.
\** Network-only 1-thread CPU mean (20 warm-up, 200 timed) on `13th Gen Intel(R) Core(TM) i7-13620H`.

![A0 training and validation curves](results/a0_seed42_curves.png)

*Compute shift (CPU → Cloud GPU):* Local CPU training for `A0` (`seed=42`, 36 epochs with early stopping) took **34m 16s wall-clock** (`1,863.0s` training loop, **~48.5 s/epoch**) on `13th Gen Intel(R) Core(TM) i7-13620H` (no local NVIDIA GPU). To run the full `A0` 3-seed noise floor plus the `A1`–`C1` ladder cleanly, Phase 3 training shifted to **Google Colab GPU** via `phase3_colab.ipynb` + `scripts/fetch_from_manifest.py` (which fetches the exact locked `data/manifest.csv` rows directly inside Colab without changing splits or uploading datasets).

*Why Phase 3 matters:* `A0` overfits heavily without normalisation or augmentation (train F1 reached ~0.92 while clean val macro F1 peaked at 0.4877 at epoch 26), and night-val macro F1 dropped to 0.2367.

## How the Decision Works

- Every image passes through `src/preprocess.py` (EXIF transpose → RGB → aspect-preserving letterbox to `128 × 128` → ImageNet normalisation).
- For `A0` (provisional), `cosine` similarity to the nearest L2-normalised training-split class mean achieved the highest familiar-val vs tune AUROC (`0.6632`), with threshold `tau = 0.74325` set at the 10th percentile of familiar-validation scores.
- `score >= tau` → `skip` (predict nearest familiar class); otherwise — or on any NaN/Inf/unreadable file/runtime error — `record` (predict `"unfamiliar"`).
- `confidence` in `inference.py` output is the temperature-scaled softmax probability of `nearest_class` (`T` from `models/decision.json`).

## Datasets & Class Pools (`data/manifest.csv`, 15,550 images; 0 leakage violations)

Raw images are git-ignored; see `data/manifest.csv`, `data/excluded.txt`, and `results/data_counts.csv` for full metadata and attribution.

| Source | Licence (as listed) | Notes |
|---|---|---|
| [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10) | GPL-2.0 | Crowd-cleaned copy of Kaggle Animals-10 (widths 60–300 px); individual photo rights may not be established |
| [Five Herbivores, Mendeley](https://data.mendeley.com/datasets/fwm6z9tv3f) | CC BY 4.0 | Roboflow export stretched to 640×640 with 3× pre-augmentation; deduplicated by base name + SHA-1 + pHash ≤ 4 |
| [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) | Annotations CC BY 4.0; images listed CC BY 2.0 | Validation + test splits, single target animal class, box area ≥ 10%, `IsDepiction != 1`; Google disclaims per-image licence guarantees |
| [iNaturalist API](https://api.inaturalist.org/v1/) | Per photo: CC0, CC BY, CC BY-NC | 1 photo/obs, filtered to `Evidence of Presence = Organism` and rejecting `Dead`/Bone/Scat/Track/Feather/Molt/Egg/Hair |

- **Familiar (9, 10,488 images, 70/15/15 split, seed 42):** `buffalo` (998), `cat` (1,241), `chicken` (1,136), `cow` (1,564), `dog` (1,247), `goat` (1,049), `horse` (1,286), `pig` (698), `sheep` (1,269).
- **Exposure (5, 1,779):** `butterfly`, `elephant`, `rabbit`, `spider`, `squirrel`.
- **Tune (4, 1,769):** `bear`, `camel`, `fox`, `zebra`.
- **Sealed (4, 1,514):** `deer`, `monkey`, `donkey`, `wild boar` *(never used for training, tuning, or debugging; only `scripts/final_eval.py` may run a model on them).*

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

*(On CPU-only machines, install `torch==2.16.0` and `torchvision==0.29.2` from `https://download.pytorch.org/whl/cpu`.)*

## Offline Inference

`inference.py` uses **ONNX Runtime, NumPy, and Pillow only** (never imports PyTorch):

```bash
python inference.py samples/cow.jpg samples/dog.jpg samples/chicken.jpg samples/pig.jpg
```

Each line is JSON: `{"image", "prediction", "nearest_class", "confidence", "score", "decision"}`.

## Reproduce Data & Baseline Training

```bash
python scripts/download_data.py
python scripts/build_manifest.py
python -m src.limits --cross-check --benchmark
python -m pytest -v
python -m src.train --overfit-test
python -m src.train --config configs/a0_seed42.json --fast-dev-run
python -m src.train --config configs/a0_seed42.json --export-provisional
```

`notebook.ipynb` also runs top to bottom on local CPU, Google Colab GPU, or Kaggle GPU.

## Current Limitations

- Provisional `A0` baseline only — weak open-set detection (`tune_AUROC = 0.6632`) and poor night performance (`0.2367` macro F1) before Phase 3 improvements.
- Web photos differ from fixed-camera 2 am infrared footage.
- A familiar animal and an unfamiliar intruder appearing in the same frame may be skipped.
- Source-style bias is possible (e.g. Mendeley `buffalo` contains many close-up farm shots of collared animals; Open Images `Cattle` occasionally includes bison-like bovines).
- Mendeley `fwm6z9tv3f` images were pre-stretched to 640×640 and rotated/sheared by Roboflow prior to publication.
