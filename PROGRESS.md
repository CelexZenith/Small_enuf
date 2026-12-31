# Progress Log

## 2026-12-30 — Phase 0: Skeleton
- Started Phase 0 setup in `c:\Projects\CodeChefAIML1` (remote: `https://github.com/CelexZenith/Small_enuf.git`).
- Copied `PLAN.md` into repo root and created `AGENTS.md` verbatim from section 1.
- Status: in progress (setting up environment, core modules, tests, and limits measurement).

### Completed
- Created git repo on `main` with `origin` = `https://github.com/CelexZenith/Small_enuf.git`.
- Added `PLAN.md`, `AGENTS.md` (verbatim section 1), `AI_USE.md`, stub `README.md`, `.gitignore`, pinned `requirements.txt` and `requirements-dev.txt`, and Section 10 directory layout (`.gitkeep` files + module stubs `src/data.py`, `src/train.py`, `src/evaluate.py`, `src/degrade.py`, `src/gradcam.py`).
- Created CPython 3.12.13 `.venv` with `torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`, `numpy==2.5.5`, `pillow==13.0.0`, `imagehash==5.0.3`, `PyWavelets==1.10.0`, `scipy==1.18.1`, `onnx==1.24.0`, `onnxscript==0.7.2`, `onnxruntime==1.32.0`, `pytest==9.2.0`, `thop==0.1.4`, `ptflops==0.7.5`.
- Implemented Phase 0 core modules (since appendix reference code was absent):
  - `src/constants.py`: zero-dependency class pool constants so `inference.py` never imports PyTorch.
  - `src/preprocess.py`: EXIF + RGB/RGBA/L letterbox + ImageNet norm evaluation path (Pillow/NumPy only) and lazy-imported training augmentation helper + synthetic night transform.
  - `src/models.py`: `BaselineCNN` (with/without BatchNorm), `EdgeNet` (depthwise-separable inverted residuals + SE), and `SlimMobileNetV3Small` (`Linear(576, 9)`).
  - `src/limits.py`: parameter count (incl. frozen + external), uncompressed FP32/FP16 size check (legacy pickle + `ZIP_STORED`), Conv2d/Linear MAC counter, `thop`/`ptflops` cross-check, and 1-thread CPU latency benchmark.
  - `src/decision.py`: pure-NumPy `msp`, `temp_msp`, `max_logit`, `energy`, `cosine`, `fit_temperature`, NLL/ECE, global and per-class quantile thresholds, fail-safe `decide`, exact tie-aware `compute_auroc`, and `compute_fpr_at_tpr`.
  - `src/splits.py`: SHA-1, 64-bit pHash, NumPy 2 `np.bitwise_count` Hamming distance matrix, Union-Find deduplication dropping conflicting labels, deterministic stratified split, cross-pool filter, and leakage checker.
  - `inference.py`: torch-free offline ONNX Runtime CLI + `predict_image()` returning JSON lines and failing safe to `"record"`.
- Added unit tests: `tests/test_limits.py`, `tests/test_decision.py`, `tests/test_splits.py`, `tests/test_inference.py`.
- Updated `PLAN.md` Section 3 with measured values from this machine (trimmed `EdgeNet` from 963,601 to 609,437 params so it sits well below MobileNetV3-Small).

### Verified
- `.venv\Scripts\python.exe -m src.limits`: all 4 models `PASS`.
- `.venv\Scripts\python.exe -m src.limits --cross-check --benchmark` (CPU: `13th Gen Intel(R) Core(TM) i7-13620H`, 1 thread, batch 1, 20 warmup, 200 timed):
  - `baseline_cnn`: 394,921 params, 1.51 MiB, MACs 63,113,472 (`thop` 63,117,824 / `ptflops` 64,477,449), CPU 11.65/11.68/13.95 ms (mean/med/p95) — PASS.
  - `baseline_cnn_bn`: 395,913 params, 1.52 MiB, MACs 63,113,472 (`thop` 63,715,840 / `ptflops` 65,075,465), CPU 12.16/12.06/14.37 ms — PASS.
  - `edgenet`: 609,437 params, 2.41 MiB, MACs 41,720,448 (`thop` 43,757,440 / `ptflops` 44,664,785), CPU 17.76/17.63/21.36 ms — PASS.
  - `mobilenet_v3_small_slim`: 932,201 params, 3.67 MiB, MACs 18,239,552 (`thop` 19,267,448 / `ptflops` 19,678,257), CPU 15.03/14.97/20.04 ms — PASS.
- `mobilenet_v3_small_slim` serialization measurements:
  - FP32: `raw=3,777,524`, `legacy=3,813,983`, `zip_stored=3,848,923` bytes.
  - FP16: `raw=1,888,898`, `legacy=1,925,356`, `zip_stored=1,959,003` bytes.
- `.venv\Scripts\python.exe -m pytest -v`: **21 passed, 0 failed** (including PyTorch-ONNX logits parity < 1e-4 on `baseline_cnn` and `mobilenet_v3_small_slim`, and subprocess offline inference test with network sockets blocked verifying PyTorch is not imported).
- No datasets were downloaded (Phase 0 rule).

### Open issues / notes
- No local NVIDIA GPU (`nvidia-smi` absent); Phases 2/3 training will likely run on Colab or Kaggle GPU.
- `tests/test_inference.py` exports with `dynamo=False`, producing 6 PyTorch deprecation warnings; verify `dynamo=True` with single-file weights in Phase 4 export.
- Human action before Phase 1/submission (`PLAN.md` Section 12): verify official task number ("Task 2" vs "Task H2").
- `PLAN.md` Section 9 still mentions the original unverified FP16 note (`3,847,923 -> 1,952,107 bytes`); actual trained checkpoint FP16 size will be measured in Phase 6.

## 2026-12-30 — Phase 1 (Step 1): Push & Source Verification
- Pushed Phase 0 commit `d20d63a` to `origin main` (`https://github.com/CelexZenith/Small_enuf.git`).
- Queried live metadata APIs (no images downloaded) via `scratch/probe_sources.py` and `scratch/probe_sources2.py`:
  - `Rapidata/Animals-10`: GPL-2.0, 23,554 rows, widths 60–300 px (mean 288.3, median 300.0), single parquet `data/train-00000-of-00001.parquet` (318.5 MB). Counts: Butterfly 1,603; Cat 1,199; Chicken 2,993; Cow 1,797; Dog 4,811; Elephant 1,037; Horse 2,598; Sheep 1,376; Spider 4,340; Squirrel 1,800.
  - Mendeley `fwm6z9tv3f` (`10.17632/fwm6z9tv3f.1`): CC BY 4.0, *Annotated Object Detection Dataset of Five Herbivorous Animal Classes* (Buffalo, Camel, Cow, Goat, Sheep; claims 10,000 images). Files: `Animal Detection.v1i.yolov8.zip` (560.4 MB) and `Dataset.rar` (554.3 MB). Per-class counts not exposed via public API; `.v1i.yolov8` filename suggests possible Roboflow pre-augmentation — inspect and deduplicate carefully after download.
  - Open Images V7: annotations CC BY 4.0, images listed CC BY 2.0 (verify per image). Verified all target boxable classes in `oidv7-class-descriptions-boxable.csv` (602 rows); confirmed no Buffalo/Donkey and `Cattle` (`/m/01xq0k1`) instead of `Cow` (plus separate `Bull`). Annotation CSV sizes: val 25.1 MB, test 77.5 MB, train 2.26 GB.
  - iNaturalist API (live taxon IDs verified — `search_web` had given wrong IDs): `Bubalus bubalis` 81925 (5,197 obs / 2,433 RG, 2,624 captive), `Equus asinus` 148030 (11,777 / 5,035 RG), `Sus scrofa` 42134 excl. `Sus scrofa domesticus` 324492 (45,346 / 36,050 RG), `Sus scrofa domesticus` 324492 (7,094 / 1,773 RG), `Capra hircus` 123070 (22,860 / 6,780 RG), `Bos taurus` 74113 (42,448 / 4,179 RG), `Ovis aries` 121578 (19,890 / 3,077 RG), `Equus caballus` 209233 (35,681 / 11,249 RG), `Canis familiaris` 47144 (104,056 / 21,251 RG), `Felis catus` 118552 (141,025 / 75,000 RG), `Gallus gallus` 882 is Red Junglefowl (domestic chicken variety is `505478`), `Camelus` 42232 (5,427 / 1,577 RG).
- Open / waiting for human approval before downloading images.

## 2026-12-31 — Phase 1 (Step 2): Download, Manifest, Dedup, Split, Contact Sheets
- Installed `pyarrow==27.0.0` (pinned in `requirements.txt`).
- Wrote `scripts/download_data.py` and `scripts/build_manifest.py`; added `test_real_manifest_has_no_leakage_if_present` to `tests/test_splits.py`.
- Downloaded all 4 sources (14,313 readable images >= 64 px recorded in `_meta.jsonl`):
  - `rapidata`: 5,000
  - `mendeley`: 2,100 (pre-cap dedup on Roboflow `.rf.` base name + SHA-1 + pHash<=4)
  - `openimages` (val+test): 3,263
  - `inaturalist`: 3,950 (CC0/CC-BY/CC-BY-NC, 1 photo/obs; `wild boar` excl. `Sus scrofa domesticus` 324492, `quality_grade=research`; domestic `chicken` 505478)
- **Important Mendeley finding (`README.roboflow.txt`):** `Animal Detection.v1i.yolov8.zip` is a Roboflow export (`education-mo9rx/animal-detection-ptcnf`, 10,756 images) stretched to 640x640, auto-contrasted, and pre-augmented to 3 rotated/sheared/brightness variants per source image. Deduping on `rf_base` + SHA-1 + pHash<=4 prevented filling caps with duplicate variants.
- Built `data/manifest.csv` (14,168 rows), `results/data_counts.csv`, and 22 contact sheets in `data/contact_sheets/`:
  - Familiar: 10,118 raw -> 10,000 kept (dups=116, conflicts=2). Per class: `buffalo` 1,049 (in=449, md=600), `cat` 1,189 (in=248, oi=350, rp=591), `chicken` 1,037 (in=250, oi=196, rp=591), `cow` 1,518 (in=298, md=300, oi=350, rp=570), `dog` 1,197 (in=248, oi=350, rp=599), `goat` 999 (in=300, md=600, oi=99), `horse` 1,235 (in=298, oi=350, rp=587), `pig` 554 (in=396, oi=158), `sheep` 1,222 (in=300, md=300, oi=65, rp=557).
  - Exposure: 1,640 -> 1,620 (dups=20). `butterfly` 345, `elephant` 339, `rabbit` 240, `spider` 348, `squirrel` 348.
  - Tune: 1,037 -> 1,034 (dups=3). `bear` 235, `camel` 648 (in=348, md=300), `fox` 106, `zebra` 45.
  - Sealed: 1,518 -> 1,514 (dups=4). `deer` 318, `donkey` 400, `monkey` 400, `wild boar` 396.
- Verified:
  - Leakage check: **PASS (0 violations)** across all pools and splits.
  - Phase 1 floor check: **PASS** (all 9 familiar classes >= 200; range 554–1,518; >= 2 sources each).
  - `pytest -v tests/test_splits.py`: **6 passed** (including real `data/manifest.csv` leakage test).
- Open issues / human audit needed before Phase 2:
  - Human must review all 22 contact sheets in `data/contact_sheets/`, list any toys/drawings/meat/carcasses/mislabels in `data/excluded.txt`, then re-run `scripts/build_manifest.py`.
  - Class imbalance ratio `cow` (1,518) / `pig` (554) = **2.74x > 2x**, so Phase 2/3 training must use class weights per `PLAN.md` Section 6.1.
  - Tune-pool classes `fox` (106) and `zebra` (45) are below the 200–500 target (from Open Images val+test alone); optionally top up from iNaturalist or OI `train` before starting Phase 2.

### Contact-sheet spot-check (4 Mendeley-heavy non-sealed sheets inspected)
- Inspected `familiar_buffalo.jpg`, `familiar_goat.jpg`, `familiar_cow.jpg`, `tune_camel.jpg` (sealed sheets left for human review per rule 1).
- Systemic issues flagged for human audit across all 22 sheets:
  - **iNaturalist non-animal / distant shots:** goat skull/skeleton (`in:obs_420986689`), camel scat/droppings (`in:obs_411139396`, `in:obs_398068813`, `in:obs_401195150`), distant landscape/tiny dots (`in:obs_406877324`, `in:obs_415932453`, `in:obs_420184693`, `in:obs_416120050`).
  - **Mendeley Roboflow export:** rotated/sheared crops with black triangular padding corners; `buffalo` contains many similar close-up shots of collared/tethered animals in the same barn environment (source-style bias risk — cross-source diagnostic in Phase 5 will be valuable).
  - **Open Images `Cattle` / `Goat`:** includes American bison (`oi:test_8d373d636e47`, `oi:test_11286c4b5309`, `oi:test_5fa8cb0d0289`), historical B&W photos (`oi:test_046e7288c50e`), and an oryx/antelope in `goat` (`oi:test_f9fa896c4d2b`).
  - **Rapidata/Animals-10:** contains white-background stock cutouts (`rp:row_6036`, `rp:row_6706`, `rp:row_6664`, `rp:row_6635`) and watermarked stock photos (`rp:row_6957`).
  - Note: contact-sheet caption tags are truncated to 20 chars for long Mendeley filenames; consider adding a grid-index sidecar before/during human cleanup.

## 2026-12-31 — Phase 1 (Step 3): iNaturalist Organism Refresh, Low-Data Top-Ups & Blank Filter
- Root-caused user findings:
  - Bones/skulls/scat/roadkill in `wild boar`, `pig`, `goat`, `camel` came from iNaturalist observations lacking `Evidence of Presence = Organism` (`term_id=22, term_value_id=24`) / `Alive or Dead = Alive` (`term_id=17, term_value_id=18`).
  - Blank/flat frames caught via grayscale stats (`gray_std < 10.0` or `center_std < 6.0` or `edge_mean < 1.8 and center_std < 15.0`).
  - Open Images `Pig` (`/m/068zj`) mixes wild boars/warthogs/occasional mislabels with domestic pigs.
- Updated `scripts/download_data.py` to enforce iNaturalist `Organism` (`22=24`) server-side and reject `Dead` (`17=19`) or `Feather/Scat/Track/Bone/Molt/Egg/Hair` client-side. Cleared and re-downloaded all iNaturalist classes (incl. low-data top-ups `pig` 546, `fox` 254 kept, `zebra` 309 kept, `bear` 170, `rabbit` 159 kept). **687 Dead/non-organism observations rejected** (incl. 166 in `wild boar`, 88 in `pig`, 78 in `fox`, 57 in `dog`).
- Updated `scripts/build_manifest.py` with uniform blank/flat image filter and `00–99` contact-sheet badges + `*_index.txt` untruncated ID sidecars.
- Rebuilt `data/manifest.csv` (**15,556 rows**, **0 leakage violations**, 8 `blank_or_flat` dropped, 5 `excluded_manual` dropped) and `results/data_counts.csv`; `pytest -v tests/test_splits.py` **6 passed**:
  - Familiar (10,494): `buffalo` 998 (in=398, md=600), `cat` 1,241, `chicken` 1,136, `cow` 1,564, `dog` 1,247, `goat` 1,049, `horse` 1,286, `pig` 704 (in=546, oi=158), `sheep` 1,269. (Max/min ratio = 2.22x > 2x -> class weights apply in Phase 2/3.)
  - Exposure (1,779): `butterfly` 345, `elephant` 339, `rabbit` 399 (in=159, oi=240), `spider` 348, `squirrel` 348.
  - Tune (1,769): `bear` 405 (in=170, oi=235), `camel` 650 (in=350, md=300), `fox` 360 (in=254, oi=106), `zebra` 354 (in=309, oi=45).
  - Sealed (1,514): `deer` 318 (oi), `donkey` 400 (in), `monkey` 400 (oi), `wild boar` 396 (in).
- Cleaned `data/excluded.txt` (11 exact verified IDs: 5 Rapidata cow cutouts/watermarks + 6 Open Images wild boar/warthog entries in `pig`; removed 10 truncated misread prefixes from old contact sheets). Note: the 6 newly verified Open Images IDs will take effect on the next `build_manifest.py` run after human review of the 22 fresh contact sheets.

### Phase 1 finalized (splits locked before any training)
- Re-ran `scripts/build_manifest.py --skip-contacts`: `Filter stats: {'blank_or_flat': 8, 'excluded_manual': 11}` (all 11 verified exclusions applied).
- Final `data/manifest.csv`: **15,550 rows** (`familiar`: 10,488 [train=7,342, val=1,573, test=1,573]; `exposure`: 1,779; `tune`: 1,769; `sealed`: 1,514). Max/min familiar ratio: `1,564 / 698 = 2.24x > 2x` (class weights apply in Phase 2/3).
- Leakage check: **PASS (0 violations)**. `pytest -v tests/test_splits.py`: **6 passed**.
- Phase 1 Gate cleared (human reviewed contact sheets and approved moving forward); splits are now locked — do not alter splits without asking (rule 8).

## 2026-12-31 — Phase 2: Baseline (`A0`, seed 42), Notebook, Provisional Export, README
- Added `src/data.py` (eval 128x128 PNG cache, aug 256px JPEG cache without letterbox bars, fixed seeded `data/night_val/`, auto balanced class weights when max/min > 2.0, Windows `num_workers=0`, guards blocking `test`/`sealed`), `src/evaluate.py` (metrics, open-set comparison of 5 scores incl. `cosine` + temperature scaling + NLL/ECE + per-class tau + FPR@95TPR, curve plots, `results/runs.csv` logger), and `src/train.py` (`--overfit-test`, `--fast-dev-run`, `--resume`, CUDA AMP, cosine+warmup, pretrained 2-stage recipe, outlier exposure, logit norm, single-file ONNX export with parity check).
- Installed and pinned `matplotlib==3.11.2`, `scikit-learn==1.10.0` (`requirements.txt`) and `nbformat==5.11.1`, `nbconvert==7.18.0`, `ipykernel==7.4.0` (`requirements-dev.txt`).
- Added `configs/a0_seed42.json`, `configs/a0_seed43.json`, `configs/a0_seed44.json`, `scripts/prepare_samples.py`, `samples/` (4 CC0/CC-BY familiar/val images + `samples/README.md`), `notebook.ipynb` (Colab/Kaggle GPU & local CPU compatible), and Phase 2 `README.md`.
- Verified:
  - 64-image overfit test: **PASS** (`train_acc = 1.0000` in 54 epochs, loss `2.1969 -> 0.1866`).
  - `--fast-dev-run`: **PASS** (2 epochs, 32/class, wrote only to `scratch/fast_dev_run`).
  - **Run A0 (seed 42)** on CPU (34m16s incl. caching; early-stopped at ep 36/60, best ep **26**; class weights applied: `cow/pig` ratio **2.24x > 2.0**):
    - Clean val: acc **0.4882**, macro F1 **0.4877** (train F1 reached 0.9178 — strong overfitting).
    - Fixed night-val: acc **0.2702**, macro F1 **0.2367**.
    - Open-set (val vs tune, 10% budget): best score **`cosine`**, AUROC **0.6632**, miss@10% **0.7942** (`tau = 0.74325`); temp scaling `T = 1.940`, NLL `1.6492 -> 1.4543`, ECE `0.1426 -> 0.0326`.
    - Limits: 394,921 network params (+ 2,304 frozen `cosine` class-mean params = **397,225 total**), 1.51 MiB FP32 state_dict, 63,113,472 MACs, 4.218 ms 1-thread CPU mean (`i7-13620H`).
  - Provisional export: `models/final.pt` (1,592,854 B / 1.52 MiB), `models/final.onnx` (1,582,812 B / 1.51 MiB), `models/decision.json` (`provisional: true`), ONNX–PyTorch max diff **`2.86e-06`**.
  - `notebook.ipynb` executed top to bottom with outputs saved (178 KB).
  - `inference.py samples/*.jpg` succeeded offline using `cosine` + ONNX Runtime (`cow`->horse/skip, `dog`->unfamiliar/record, `chicken`->chicken/skip, `pig`->sheep/skip).
  - `pytest -v`: **22 passed, 0 failed** (6 legacy ONNX exporter deprecation warnings).
- Open issues / next steps:
  - Phase 3 (`A1`–`C1`) plus A0 seeds 43 & 44 (for the 3-seed noise floor) — recommend running on free Colab/Kaggle GPU for ~1–2 min/run instead of ~30 min/run on CPU.
  - Note: `results/runs.csv` logs `params=394921` (network only) while `models/decision.json` records `extra_params=2304` for `cosine` prototypes; keep both transparent in Phase 4/7 reporting.

## 2026-12-31 — Phase 3 Prep: CPU → Google Colab GPU Transition
- **Local CPU timing recorded:** `A0` (`seed=42`) took **34m 16s wall-clock** (`1,863.0s` training loop, **~48.5 s/epoch**, early-stopped at ep 36/60) on `13th Gen Intel(R) Core(TM) i7-13620H` (no NVIDIA GPU locally). At ~25–35 min/run, running `A0` seeds 43–44 + `A1`–`C1` + final 3 seeds locally would take ~5–6 hours; shifted Phase 3 training to **Google Colab GPU** (`phase3_colab.ipynb`).
- Fixed 3 subtle bugs discovered before launching Phase 3:
  1. `src/train.py`: `backbone_lr` stayed stuck at `0.0` after head-only warm-up epochs when `scheduler="none"`.
  2. `src/train.py`: reset early-stopping `bad_epochs = 0` when transitioning from head-only to full fine-tuning (`epoch == head_only_epochs + 1`).
  3. `src/preprocess.py`: switched `_maybe_night` to `torch.rand`/`torch.randint` so multi-worker Linux DataLoaders on Colab generate independent night augmentations per worker while remaining seed-deterministic.
- Added `scripts/fetch_from_manifest.py` (reconstructs exact locked rows from `data/manifest.csv` directly on Colab datacenter internet; skips `test` and `sealed` by default so splits never drift and sealed discipline holds).
- Added Phase 3 configs `configs/a1_seed42.json`–`configs/c1_seed42.json` and turnkey `phase3_colab.ipynb` (keeps Colab's preinstalled CUDA PyTorch, logs GPU info to `results/colab_env.json`, runs `A0` seeds 43–44 noise floor + `A1`–`C1` with Section 6.2 keep/reject rules + winning 3-seed check, zips tiny outputs into `phase3_colab_outputs.zip`).
- Updated `README.md` documenting local CPU timing and the shift to Google Colab GPU.

## 2026-12-31 — Phase 3 Complete (Google Colab Tesla T4 GPU)
- Unpacked `phase3_colab_outputs.zip` (83 files) from Google Colab (**Tesla T4**, `torch 2.14.1+cu130`). Verified zero unexpected zip paths; all 13 runs logged in `results/runs.csv` (local CPU `A0` seed 42 + 12 Colab T4 runs).
- **`A0` 3-seed noise floor:** `val_macro_f1` = `[0.4877, 0.4922, 0.4932]` → mean **0.4910**, std **0.0029**, **`2×std = 0.0059`**.
- **Ladder outcomes (`results/phase3_decisions.json`, seed 42):**
  - `A1` (parent `A0`, +BatchNorm): `val_f1` **0.4373** (`-0.0504`), `night_f1` 0.1837 → **REJECT** (overfit faster).
  - `A2` (parent `A0`, +standard aug): `val_f1` **0.4858** (`-0.0019` vs noise floor `0.0059`), `night_f1` 0.2800 → **NO CLEAR EFFECT / REJECT**.
  - `A3` (parent `A0`, +night aug p=0.4): `val_f1` **0.4912** (`+0.0035`), `night_f1` **0.3461** (`+0.1094`), `tune_miss` 0.7824 → **KEEP**.
  - `A4` (parent `A3`, +cosine LR w/ 3-ep warmup): `val_f1` **0.5075** (`+0.0163`), `night_f1` **0.3557**, `tune_miss` **0.7281** → **KEEP**.
  - `A5` (parent `A4`, `EdgeNet` scratch): `val_f1` **0.3813** (`-0.1262`) → **REJECT**.
  - `B1` (parent `A4`, `MobileNetV3-Small` slim scratch): `val_f1` **0.3530** (`-0.1545`) → **REJECT**.
  - `B2` (parent `B1`, ImageNet weights + 2-stage fine-tune): `val_f1` **0.6808** (`+0.3278`), `night_f1` **0.5815**, `tune_AUROC` **0.7210**, `tune_miss` **0.7145** → **KEEP**. *(Changes both init weights and fine-tuning recipe.)*
  - `C1` (parent `B2`, outlier exposure weight=0.5): `val_f1` **0.6678** (`-0.0130`, within `-0.02`), `night_f1` **0.5713**, `tune_AUROC` **0.7056**, `tune_miss` **0.6970** (`cosine`) → **KEEP**.
- **`C1` 3-seed summary (`seeds 42, 43, 44`):** `val_macro_f1` = `[0.6678, 0.6633, 0.6709]` (mean **0.6673 ± 0.0038**); `night_val_macro_f1` = `[0.5713, 0.5689, 0.5756]` (mean **0.5719 ± 0.0034**); `cosine miss@10%` = `[0.6970, 0.7140, 0.7049]` (mean **0.7053 ± 0.0085**). On `seed=43`, `msp` edged `cosine` AUROC (`0.7111` vs `0.7065`) but gave worse `miss@10%` (`0.7914`).
- **Pre-fixed Section 7 selection:** among eligible `seed=42` runs within 2 pts of `B2` (`0.6808`), `C1` had lowest `tune_miss@10%` (`0.6970` vs `0.7145`). Among the 3 `C1` seeds, **`C1_seed44`** has highest clean `val_macro_f1` (`0.6709`). Note transparently: `B2` (1 seed) scored higher on clean F1, night F1, and AUROC, while `C1` scored lower on `miss@10%`.

## 2026-12-31 — Phase 4 (Candidate Prepared — Awaiting Approval Before `frozen` Tag)
- Added `scripts/freeze_phase4.py`; ran score comparison (`A0`, `A4`, `B2`, `C1` seeds 42–44), budget trade-off curve (`1%, 5%, 10%, 20%`), export, parity, limits, and local 1-thread CPU latency benchmarks (never touched `test` or `sealed`).
- Selected **`C1_seed44`** by pre-fixed `PLAN.md` Section 7 rule (`C1` won eligible `seed=42` runs within 2 pts of `B2` on `tune_miss@10%`: 0.6970 vs 0.7145; `C1_seed44` had highest clean `val_macro_f1` = 0.6709 among `C1` seeds 42–44).
- Score type: **`cosine`** (local CPU FP32 recomputed: `AUROC=0.7051`, global `tau=0.47868`, `miss@10%=0.6976`; per-class `tau` gave `0.7558` -> NOT kept).
- Exported non-provisional candidate: `models/final.pt` (**3,859,943 B / 3.68 MiB**), `models/final.onnx` (**3,738,467 B / 3.57 MiB**), `models/decision.json` (`provisional: false`).
- Parity: logits max diff **`1.55e-06`**, features max diff **`5.01e-06`** (< 1e-4).
- Limits (incl. 5,184 frozen cosine class-mean params): **937,385 params**, **18,239,552 MACs** (`thop` 19,267,448 / `ptflops` 19,678,257) — **PASS**.
- Local 1-thread CPU latency (`13th Gen Intel(R) Core(TM) i7-13620H`, 20 warmup, 200 timed):
  - preprocess only: **3.604 ms** mean (med 3.460, p95 4.537)
  - PyTorch forward: **4.248 ms** mean (med 3.947, p95 5.744)
  - ONNX forward: **0.977 ms** mean (med 0.891, p95 1.296)
  - End-to-end (ONNX): **4.557 ms** mean (med 4.456, p95 5.420)
- `pytest -v`: **22 passed, 0 failed**.
- Waiting for human approval before committing and tagging `frozen` (then Phase 5 `final_eval.py`).

## 2026-12-31 — Phase 5 Complete: Single Sealed Final Evaluation
- Added `src/degrade.py`, `src/gradcam.py`, and `scripts/final_eval.py` (refuses to re-run once `results/sealed_eval.json` exists).
- Verified `scripts/final_eval.py --dry-run` on `val` + `tune` (5m 5s; wrote only to `scratch/final_eval_dry_run/`). Caught a Mendeley mislabeled cow/buffalo in `tune/camel` (`mendeley_00280.jpg`) and 3 sheared near-duplicate camel photos.
- Verified `models/` matched `frozen` tag (`git diff --stat frozen -- models/` empty).
- Executed **single real sealed evaluation** (`familiar test` = 1,573, `sealed` = 1,514: `deer` 318, `monkey` 400, `donkey` 400, `wild boar` 396; 32m 12s on `i7-13620H` CPU):
  - **`C1_seed44` (frozen):** acc **0.6465**, macro F1 **0.6448**, unnec-record **10.24%** (per-class: `chicken` 5.8% to `pig` 15.4%), missed-unfamiliar **75.43%**, AUROC **0.7237**, FPR@95TPR **0.7088**.
  - **`A0_seed42` (baseline, same split):** acc **0.4698**, macro F1 **0.4656**, unnec-record **10.17%**, missed-unfamiliar **81.37%**, AUROC **0.6438**, FPR@95TPR **0.8646**.
  - Sealed miss rate per class (95% bootstrap CI): `wild boar` **61.6%** [56.8, 66.2], `donkey` **71.0%** [66.5, 75.5], `deer` **78.6%** [73.9, 83.0], `monkey` **91.0%** [88.3, 93.8].
  - Sealed miss rate by source: `inaturalist` **66.3%** [62.9, 69.6] vs `openimages` **85.5%** [82.9, 88.0].
  - Synthetic degradation sweep: strictly fail-safe (`bright_1.0→0.05` + noise pushed unnec-record `10.8%→99.9%` and missed-unfamiliar `74.6%→0.0%`; `ir_vignette`: `18.6% / 59.8%`; `motion_blur 3→7→11`: `10.4%→13.6%→21.5% / 75.2%→72.7%→66.5%`).
- Verified refusal guard: second invocation exited with **`EXIT=2`** (`REFUSING TO RUN`).
- Fixed mistake examples saved for human review/write-up (`results/gradcam_missed_intruders.png`, `results/gradcam_unnecessary_records.png`, `results/confused_images_grid.png`).

## 2026-12-31 — Phase 6 Complete: Bonus Items 1–3
- Item 1 (confused images): saved notes in `results/confused_images_notes.md` for all 8 images in `results/confused_images_grid.png` (3 of 8 are tightly cropped/rotated Mendeley Roboflow shots).
- Item 2 (night stress test plot): generated `results/night_stress_test.png` from saved `results/sealed_eval.json` numbers (no model re-run on sealed). All 5 fail-safe checks returned **`true`** (dimming record monotonic up, miss monotonic down; blur record monotonic up, miss monotonic down; IR+vignette fails safe; pitch-dark 0.05+noise records 99.9% and misses 0.0%).
- Item 3 (FP16 size reduction): wrote `scripts/bonus_phase6.py` and evaluated on familiar `val + tune` ONLY (`models/runs/C1_seed44/final_fp16.pt`):
  - Size: **`3,859,943 B` → `1,970,372 B` (`-48.95%`)**; parameter count unchanged (`937,385`).
  - Metric deltas (`FP16 - FP32`, val+tune): `val_acc +0.0019`, `val_macro_f1 +0.0013`, `val_unnec_rec +0.0045`, `tune_miss -0.0011`, `tune_auroc -0.0004`.
- Item 4 (optional `night_replay.py`) and INT8 not run (only if requested).

## 2026-12-31 — Phase 7 Complete: Packaging, README Generator, AI_USE Draft, Audit
- Added `scripts/update_readme.py` and generated final `README.md` strictly from files in `results/` and `data/manifest.csv` (zero hand-typed metrics).
- Drafted `AI_USE.md` documenting all 3 AI tools, key decisions, and 7 concrete issues caught and fixed.
- Updated and executed `notebook.ipynb` top to bottom (14 cells, 675 KB, reads saved `results/` + displays all curves/tables/sealed summary/offline inference smoke test).
- Verified `src.limits` on `models/final.onnx` (`937,385` params incl. `5,184` class means, `3.57 MiB`, `18,239,552` MACs; `thop` `19,267,448` / `ptflops` `19,678,257`) — **PASS**.
- Verified `pytest -v`: **22 passed, 0 failed**.
- Verified `models/` unchanged since `frozen` tag.
- Open items: verify official task number ("Task 2" vs "Task H2") and verify the public GitHub repo view in a private window before submitting.

## 2026-12-31 — Documentation Cleanup
- Updated `AI_USE.md` with documented user reviews, contact-sheet flags, Colab T4 Phase 3 run, and approval milestones.
- Cleaned up wording in `AI_USE.md`, `README.md`, and `scripts/update_readme.py`; no model, data, or metric files were modified.
- Added standalone `USAGE.md` (3-package offline quick start, verbatim sample JSON output, field guide, Python `predict_image()` example, and optional test/limits/dry-run commands) and linked it from `README.md` and `scripts/update_readme.py`.
