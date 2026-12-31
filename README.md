# Small enough

An open-set farm-animal classifier for an offline, battery-powered camera (CodeChef-VIT AI/ML Recruitment 2027, Task 2).
**Familiar animal → `skip`; unfamiliar or unsure (including errors/NaNs) → `record`.**

![Familiar training samples](results/dataset_preview.jpg)

## Results (`results/sealed_eval.json` — single sealed run on `frozen` model)

**Metric definitions:**
- **Unnecessary-record rate** = familiar test frames marked `record` / all familiar test frames.
- **Missed-unfamiliar rate** = unfamiliar (sealed) frames marked `skip` / all unfamiliar frames.
- **Accuracy and macro F1** = 9-class argmax on the familiar test split (`n=1,573`), independent of threshold `τ`.

### Baseline (`A0`) vs Final (`C1_seed44`) on the exact same test + sealed splits

| Metric | `A0_seed42` (from scratch) | **`C1_seed44` (final, frozen)** | Limit |
|---|---:|---:|---|
| Parameters (incl. frozen `cosine` means) | 397,225 | **937,385** | `≤ 1,000,000` (PASS) |
| Saved `.pt` size (FP32, uncompressed) | 1.51 MiB | **3.67 MiB** (3,859,943 B) | `≤ 5 MiB` (PASS) |
| Saved `.onnx` size (single file) | — | **3.57 MiB** (3,738,467 B) | `≤ 5 MiB` (PASS) |
| MACs per image (`src.limits` / `thop` / `ptflops`) | 63,113,472 | **18,239,552** / 19,267,448 / 19,678,257 | `≤ 100,000,000` (PASS) |
| Familiar test accuracy | 0.4698 | **0.6465** | — |
| Familiar test macro F1 | 0.4656 | **0.6448** | — |
| Unnecessary-record rate (`τ` set on val @ 10%) | 10.2% | **10.2%** | ~10% budget |
| Missed-unfamiliar rate (sealed, `n=1,514`) | 81.4% | **75.4%** | lower is better |
| AUROC (familiar test vs sealed) | 0.6438 | **0.7237** | higher is better |
| FPR@95TPR (unfamiliar positive, report only) | 86.5% | **70.9%** | lower is better |

**Local 1-thread CPU latency** (`13th Gen Intel(R) Core(TM) i7-13620H`, batch size 1, 20 warm-up, 200 timed):
- Preprocessing only (Pillow + NumPy): **3.604 ms** mean (med 3.46, p95 4.537)
- PyTorch forward only: **4.248 ms** mean (med 3.947, p95 5.744)
- ONNX Runtime forward only: **0.977 ms** mean (med 0.891, p95 1.296)
- End-to-end (load + preprocess + ONNX forward): **4.557 ms** mean (med 4.456, p95 5.42)
- ONNX–PyTorch parity: logits max diff **`1.55e-06`**, features max diff **`5.01e-06`** (`< 1e-4`).

### Per-class familiar test metrics & unnecessary-record rate

| Familiar Class | Support | Precision | Recall | F1 | Unnecessary-Record Rate |
|---|---:|---:|---:|---:|---:|
| `cow` | 234 | 0.6257 | 0.5000 | 0.5558 | 9.0% |
| `buffalo` | 149 | 0.5900 | 0.7919 | 0.6762 | 13.4% |
| `goat` | 158 | 0.5928 | 0.6266 | 0.6092 | 13.3% |
| `sheep` | 191 | 0.6816 | 0.6387 | 0.6595 | 11.0% |
| `horse` | 193 | 0.6178 | 0.7202 | 0.6651 | 10.4% |
| `pig` | 104 | 0.4599 | 0.6058 | 0.5228 | 15.4% |
| `dog` | 187 | 0.6243 | 0.5775 | 0.6000 | 9.6% |
| `cat` | 186 | 0.8014 | 0.6075 | 0.6911 | 7.5% |
| `chicken` | 171 | 0.8415 | 0.8070 | 0.8239 | 5.8% |

### Sealed miss rate per class & by source (95% bootstrap CI)

| Sealed Class | Source | Count | Missed (Skipped) | Miss Rate | 95% Bootstrap CI |
|---|---|---:|---:|---:|---|
| `deer` | `openimages` | 318 | 250 | 78.6% | [73.9%, 83.0%] |
| `monkey` | `openimages` | 400 | 364 | 91.0% | [88.2%, 93.8%] |
| `donkey` | `inaturalist` | 400 | 284 | 71.0% | [66.5%, 75.5%] |
| `wild boar` | `inaturalist` | 396 | 244 | 61.6% | [56.8%, 66.2%] |

**By source (diagnostic for source bias):**

| Source | Count | Missed (Skipped) | Miss Rate | 95% Bootstrap CI |
|---|---:|---:|---:|---|
| `inaturalist` | 796 | 528 | 66.3% | [62.9%, 69.6%] |
| `openimages` | 718 | 614 | 85.5% | [82.9%, 88.0%] |

![Confusion matrix](results/confusion_matrix.png)
![Score distribution](results/score_histogram.png)
![Unnecessary-record rate per class](results/per_class_record_rate.png)
![Sealed miss rate per class with 95% CI](results/unfamiliar_miss_rate_ci.png)

### Experiment ladder (`results/runs.csv`, 13 runs)

- **`A0` 3-seed noise floor** (`val_macro_f1`): mean **0.4910**, std **0.0029**, `2×std` = **0.0059**.
- **`C1` 3-seed summary** (`seeds 42, 43, 44`): clean val macro F1 **0.6673 ± 0.0038**, night-val macro F1 **0.5719 ± 0.0034**.
- **Pre-fixed selection (`PLAN.md` Section 7):** among `seed=42` runs within 2 points of best clean val macro F1 (`B2`: 0.6808), `C1` had lowest tune miss@10% (0.6970 vs 0.7145). Among `C1`'s 3 seeds, `C1_seed44` was selected by highest clean val macro F1 (0.6709). *(Note: `B2` changes both initial weights and fine-tuning recipe relative to `B1`, and on `seed=42` `B2` scored higher on clean F1, night F1, and AUROC while `C1` achieved lower miss@10%.)*

| Run | Parent | Seed | One Change | Val Acc | Val Macro F1 | Night-Val F1 | Score | Tune AUROC | Tune Miss@10% | Kept? |
|---|---|---:|---|---:|---:|---:|---|---:|---:|:---:|
| `A0` | `none` | 42 | BaselineCNN, no augmentation | 0.4882 | 0.4877 | 0.2367 | `cosine` | 0.6632 | 0.7942 | baseline |
| `A0` | `none` | 43 | BaselineCNN, no augmentation | 0.4933 | 0.4922 | 0.1906 | `cosine` | 0.6648 | 0.7784 | baseline |
| `A0` | `none` | 44 | BaselineCNN, no augmentation | 0.4978 | 0.4932 | 0.2319 | `cosine` | 0.6814 | 0.7422 | baseline |
| `A1` | `A0` | 42 | add BatchNorm | 0.4463 | 0.4373 | 0.1837 | `cosine` | 0.6319 | 0.7931 | NO |
| `A2` | `A0` | 42 | standard augmentation (RandomResizedCrop 0.5-1.0, HFlip, ColorJitter) | 0.4921 | 0.4858 | 0.28 | `temp_msp` | 0.6489 | 0.8101 | NO |
| `A3` | `A0` | 42 | night augmentation (p=0.4) | 0.4984 | 0.4912 | 0.3461 | `cosine` | 0.6665 | 0.7824 | YES |
| `A4` | `A3` | 42 | cosine LR schedule with 3-epoch warm-up | 0.5099 | 0.5075 | 0.3557 | `cosine` | 0.6731 | 0.7281 | YES |
| `A5` | `A4` | 42 | architecture -> EdgeNet (depthwise-separable + residual + SE) | 0.3846 | 0.3813 | 0.2658 | `temp_msp` | 0.576 | 0.8587 | NO |
| `B1` | `A4` | 42 | architecture -> slim MobileNetV3-Small, random init | 0.3617 | 0.353 | 0.2207 | `temp_msp` | 0.5712 | 0.8689 | NO |
| `B2` | `B1` | 42 | ImageNet weights + 2-stage fine-tuning (3 ep head-only, <=20 ep full, backbone lr 1e-4, head lr 1e-3) | 0.686 | 0.6808 | 0.5815 | `cosine` | 0.721 | 0.7145 | YES |
| `C1` | `B2` | 42 | outlier exposure (weight=0.5 on exposure pool) | 0.6739 | 0.6678 | 0.5713 | `cosine` | 0.7056 | 0.697 | YES |
| `C1` | `B2` | 43 | outlier exposure (weight=0.5 on exposure pool) | 0.6682 | 0.6633 | 0.5689 | `msp` | 0.7111 | 0.7914 | extra seed |
| `C1` | `B2` | 44 | outlier exposure (weight=0.5 on exposure pool) | 0.6764 | 0.6709 | 0.5756 | `cosine` | 0.7048 | 0.7049 | extra seed |

![A0 training curves](results/a0_seed42_curves.png)
![C1 training curves](results/c1_seed44_curves.png)

*Note on `C1` loss curve:* training loss includes `+ 0.5 × outlier_exposure_loss` (whose floor on 9 uniform classes is `0.5 × ln(9) ≈ 1.10`), so training loss sits above pure 9-class validation loss.

### Mistake examples (fixed selection rule — human write-up)

Grad-CAM shows where the network looked, **not** proof of why it failed.

![Highest-scoring missed intruders](results/gradcam_missed_intruders.png)
![Lowest-scoring unnecessary records](results/gradcam_unnecessary_records.png)

- **Missed intruder (highest-scoring sealed image marked `skip`):** `data/raw/openimages/deer/oi_fbea7c85b5d9b3d1.jpg` (`deer`, nearest=`buffalo`, score=`0.7803` vs `τ=0.4787`) — *(see note below; human: write your final explanation in your own words in `AI_USE.md` / here after viewing).*
- **Unnecessary record (lowest-scoring familiar test image marked `record`):** `data/raw/inaturalist/buffalo/inat_314217368.jpg` (`buffalo`, nearest=`horse`, score=`0.1668` vs `τ=0.4787`) — *(human: write your final explanation in your own words after viewing).*

### Bonus analyses (`results/phase6_bonus.json`)

1. **Confused images grid:** ![Most confident familiar misclassifications](results/confused_images_grid.png) — short visual notes in [results/confused_images_notes.md](results/confused_images_notes.md) (3 of the top 8 are tightly cropped/rotated Mendeley Roboflow shots).
2. **Synthetic night & blur stress test** *(synthetic effects, not real infrared footage)*: **all 5 fail-safe checks = `true`** — dimming + Poisson-Gaussian noise and motion blur monotonically increase recordings and decrease missed intruders (at `bright_0.05_noise`, unnecessary-record = **99.9%**, missed-unfamiliar = **0.0%**).

![Synthetic night and blur stress test](results/night_stress_test.png)

| Condition (synthetic) | Fam. Acc | Fam. Macro F1 | Unnec. Record | Missed Unfamiliar | AUROC |
|---|---:|---:|---:|---:|---:|
| `clean` | 0.6465 | 0.6448 | 10.2% | 75.4% | 0.7237 |
| `bright_1.0_noise` | 0.6440 | 0.6433 | 10.8% | 74.6% | 0.7207 |
| `bright_0.5_noise` | 0.6287 | 0.6278 | 14.4% | 68.1% | 0.7089 |
| `bright_0.25_noise` | 0.5830 | 0.5798 | 25.6% | 53.2% | 0.6873 |
| `bright_0.1_noise` | 0.4221 | 0.4129 | 66.9% | 15.5% | 0.6526 |
| `bright_0.05_noise` | 0.2314 | 0.1960 | 99.9% | 0.0% | 0.5892 |
| `ir_vignette` | 0.5270 | 0.5269 | 18.6% | 59.8% | 0.6936 |
| `motion_blur_3` | 0.6421 | 0.6406 | 10.4% | 75.2% | 0.7202 |
| `motion_blur_7` | 0.6154 | 0.6156 | 13.6% | 72.7% | 0.6812 |
| `motion_blur_11` | 0.5690 | 0.5674 | 21.5% | 66.5% | 0.6469 |

3. **Size reduction (FP16):** saving `models/final.pt` in FP16 cuts size from **3,859,943 B** to **1,970,372 B** (**-48.95%**; parameter count unchanged at 937,385). Measured on familiar `val + tune` only (never re-run on `sealed`): `Δ val_acc = +0.0019`, `Δ val_macro_f1 = +0.0013`, `Δ tune_AUROC = -0.0004`, `Δ tune_miss@10% = -0.0011`.

## How the Decision Works

- All preprocessing lives in `src/preprocess.py` (EXIF orientation fix → RGB → aspect-preserving letterbox to `128 × 128` → ImageNet mean/std). Evaluation and offline inference use Pillow + NumPy only.
- Familiarity score is **`cosine` similarity** between the model's 576-d penultimate feature vector and the nearest L2-normalised class-mean prototype computed from the training split (`9 × 576 = 5,184` frozen parameters stored in `models/final.pt` and `models/decision.json`). Higher = more familiar.
- Threshold **`τ = 0.47868`** is the 10th percentile of familiar-validation scores (`val`-only; per-class thresholds were worse on tune at 0.7558 vs 0.6976 and were not kept).
- **Fail-safe rule:** finite `score >= τ` → `skip` (predict nearest familiar class); otherwise — including NaN/Inf, unreadable image, or runtime error — `record` (predict `"unfamiliar"`).
- **`confidence`** in `inference.py` JSON output is the temperature-scaled softmax probability of `nearest_class` (`T = 1.0000` in `models/decision.json`).
- **Farmer's record-budget trade-off** (`familiar val` vs `tune`, [results/phase4_budget_tradeoff.png](results/phase4_budget_tradeoff.png)):

| Val Record Budget | Threshold `τ` | Actual Val Record Rate | Tune Miss Rate |
|---:|---:|---:|---:|
| 1% | `0.2554` | 1.0% | 95.9% |
| 5% | `0.3862` | 5.0% | 85.7% |
| 10% | `0.4787` | 10.0% | 69.8% |
| 20% | `0.5448` | 20.0% | 53.9% |

## Datasets & Licences (15,550 images in `data/manifest.csv`; 0 leakage violations)

Raw images are git-ignored; `data/manifest.csv`, `data/excluded.txt`, and `results/data_counts.csv` hold all metadata, hashes, URLs, licences, and attributions.

| Source | Licence (as listed) | Notes |
|---|---|---|
| [Rapidata/Animals-10](https://huggingface.co/datasets/Rapidata/Animals-10) | GPL-2.0 | Crowd-cleaned copy of Kaggle Animals-10 (widths 60–300 px); rights to individual photos may not be established |
| [Five Herbivores, Mendeley](https://data.mendeley.com/datasets/fwm6z9tv3f) (`10.17632/fwm6z9tv3f.1`) | CC BY 4.0 | Roboflow export stretched to 640×640, auto-contrasted, 3× pre-augmented (rotation/shear/brightness); deduplicated by `.rf.` base name + SHA-1 + pHash ≤ 4. Dry-run found a mislabeled cow/buffalo inside `camel` |
| [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) | Annotations CC BY 4.0; images listed CC BY 2.0 | Validation + test splits, single target animal class, box ≥ 10% of frame, `IsDepiction != 1`. Google disclaims per-image licence guarantees. No `Buffalo` or `Donkey` class; `Cow` is `Cattle` (`/m/01xq0k1`) |
| [iNaturalist API](https://api.inaturalist.org/v1/) | Per photo: CC0, CC BY, CC BY-NC | 1 photo per observation; filtered to `Evidence of Presence = Organism` (`term_id=22, term_value_id=24`), rejecting `Dead` (`17=19`) and Bone/Scat/Track/Feather/Molt/Egg/Hair |

## Class Pools

- **Familiar (9 classes, 10,488 images — train 7,342 / val 1,573 / test 1,573, seed 42):** `buffalo` (998), `cat` (1,241), `chicken` (1,136), `cow` (1,564), `dog` (1,247), `goat` (1,049), `horse` (1,286), `pig` (698), `sheep` (1,269)
- **Exposure (5 classes, 1,779 images — `C1` outlier-exposure training only):** `butterfly` (345), `elephant` (339), `rabbit` (399), `spider` (348), `squirrel` (348)
- **Tune (4 classes, 1,769 images — score/model selection only):** `bear` (405), `camel` (650), `fox` (360), `zebra` (354)
- **Sealed (4 classes, 1,514 images — single run via `scripts/final_eval.py`):** `deer` (318), `donkey` (400), `monkey` (400), `wild boar` (396)

*Pretraining note:* `monkey` and `wild boar` are ImageNet-1k classes (and ImageNet-1k also contains deer look-alikes such as gazelle/impala/hartebeest and water buffalo), so ImageNet-pretrained backbones have prior exposure to some sealed classes.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
```

*(On CPU-only machines, install `torch==2.16.0` and `torchvision==0.29.2` from `https://download.pytorch.org/whl/cpu`.)*

## Offline Inference

`inference.py` requires **ONNX Runtime, NumPy, and Pillow only** (never imports PyTorch):

```bash
python inference.py samples/cow.jpg samples/dog.jpg samples/chicken.jpg samples/pig.jpg
```

Each stdout line is JSON: `{"image", "prediction", "nearest_class", "confidence", "score", "decision"}`.

## Reproduce Training

- **Compute shift (CPU → Cloud GPU):** local `A0` (`seed=42`, 36 epochs) took **34m 16s wall-clock** (1863.0s training loop, ~48.5 s/epoch) on `13th Gen Intel(R) Core(TM) i7-13620H` (no local NVIDIA GPU). Phase 3 therefore ran on **Colab Tesla T4** (`torch 2.14.1+cu130`) using `phase3_colab.ipynb` and `scripts/fetch_from_manifest.py` (which fetches the exact locked rows of `data/manifest.csv` without re-splitting or downloading `test`/`sealed`).
- Commands:

```bash
python scripts/fetch_from_manifest.py        # exact locked manifest (skips test/sealed by default)
python -m src.limits --cross-check --benchmark
python -m pytest -v
python -m src.train --overfit-test
python -m src.train --config configs/a0_seed42.json --fast-dev-run
python scripts/freeze_phase4.py
# scripts/final_eval.py refuses to re-run once results/sealed_eval.json exists.
python scripts/bonus_phase6.py
python scripts/update_readme.py
```

`notebook.ipynb` runs top to bottom calling `src/`; `phase3_colab.ipynb` reproduces the full Phase 3 GPU ladder.

## Limitations

- **Single-frame / multi-animal:** if a familiar animal and an intruder appear together, the model may skip the frame.
- **Domain gap:** web photos differ from fixed-camera 2 am infrared footage; the night stress test uses **synthetic** effects only.
- **High miss rate at strict 10% record budget:** sealed miss rate is **75.4%** (`monkey` **91.0%**, `deer` **78.6%**, `donkey` **71.0%**, `wild boar` **61.6%**). Raising the budget lowers missed intruders (on tune: 69.8% at 10% vs 53.9% at 20%).
- **Pretraining exposure:** ImageNet-1k includes `monkey`, `wild boar`, water buffalo, and deer look-alikes.
- **Source bias:** sealed miss rate differed sharply by source (`inaturalist`: **66.3%** vs `openimages`: **85.5%**). Familiar `buffalo` and `goat` rely heavily on Mendeley's stretched/rotated Roboflow export.
- **Ladder path caveat:** because `A1` (BatchNorm) and `A2` (standard augmentation) were not kept by the pre-fixed Section 6.2 rule, `A3`–`C1` trained with `standard_aug=False`. `B2` changed both initial weights and the fine-tuning recipe.
- **Not yet run:** optional cross-source hold-out retraining diagnostic, INT8 static quantisation, and `scripts/night_replay.py`.
- **Dataset licensing & noise:** see dataset table above; `results/confused_images_grid.png` and dry-run Grad-CAMs show Mendeley close-up/mislabeled photos and Open Images taxonomy edge cases (e.g. taxidermy moose labeled `deer`, wild boars mixed into `pig` before manual exclusions).
