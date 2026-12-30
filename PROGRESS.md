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
