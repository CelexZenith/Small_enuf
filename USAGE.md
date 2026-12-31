# Model Usage Guide (Quick Start)

This guide shows how to run the frozen **Small enough** model (`models/final.onnx` + `models/decision.json`) on your machine with **no PyTorch and no GPU required**.

## 1. Quick Start (Inference Only)

`inference.py` uses **ONNX Runtime, NumPy, and Pillow only** (it never imports PyTorch and works offline).

```bash
git clone https://github.com/CelexZenith/Small_enuf.git
cd Small_enuf
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

Install only the 3 inference packages:

```bash
pip install onnxruntime numpy pillow
```

Run inference on the 4 included sample images (CC-licensed familiar validation images; see [samples/README.md](samples/README.md)):

```bash
python inference.py samples/cow.jpg samples/dog.jpg samples/chicken.jpg samples/pig.jpg
```

## 2. Example Output

One JSON line is printed per image on `stdout`:

```json
{"image": "samples/cow.jpg", "prediction": "cow", "nearest_class": "cow", "confidence": 0.370094, "score": 0.649872, "decision": "skip"}
{"image": "samples/dog.jpg", "prediction": "unfamiliar", "nearest_class": "sheep", "confidence": 0.453455, "score": 0.340773, "decision": "record"}
{"image": "samples/chicken.jpg", "prediction": "chicken", "nearest_class": "chicken", "confidence": 0.234395, "score": 0.591066, "decision": "skip"}
{"image": "samples/pig.jpg", "prediction": "dog", "nearest_class": "dog", "confidence": 0.537378, "score": 0.62174, "decision": "skip"}
```

*(Sample outputs reflect the frozen `C1_seed44` model: `cow` and `chicken` are correctly skipped, `dog` falls below `τ` and is recorded as `unfamiliar`, and `pig` is misclassified as `dog`.)*

## 3. What Each Field Means

| Field | Meaning |
|---|---|
| `image` | Input image path (POSIX format). |
| `prediction` | Nearest familiar class if `decision == "skip"`, otherwise `"unfamiliar"`. |
| `nearest_class` | Closest of the 9 familiar classes (`null` if the image could not be read). |
| `confidence` | Temperature-scaled softmax probability of `nearest_class` (`T = 1.0` in `models/decision.json`). |
| `score` | Cosine similarity between the image's 576-d embedding and the nearest training class mean (`null` on error). Higher = more familiar. |
| `decision` | `"skip"` if finite `score >= 0.47868` (`τ`), otherwise `"record"`. |

**Fail-safe rule:** any unreadable file, corrupt image, non-finite value (`NaN`/`Inf`), or runtime error returns `"prediction": "unfamiliar"` and `"decision": "record"`.

## 4. Test Your Own Image(s)

Pass one or more image paths (supports RGB, greyscale, and RGBA images; EXIF rotation is applied automatically):

```bash
python inference.py path/to/photo.jpg path/to/another.png
```

Pass a whole folder of `.jpg` images:

- **Windows (PowerShell):**
  ```powershell
  python inference.py (Get-ChildItem "path\to\folder\*.jpg" | ForEach-Object FullName)
  ```
- **Linux / macOS:**
  ```bash
  python inference.py path/to/folder/*.jpg
  ```

Optional flags to point at custom model/config files:

```bash
python inference.py --model models/final.onnx --decision models/decision.json path/to/photo.jpg
```

## 5. Call From Python

```python
from inference import predict_image

result = predict_image("samples/cow.jpg")
print(result)
# {'image': 'samples/cow.jpg', 'prediction': 'cow', 'nearest_class': 'cow', ...}
```

For scoring many images in a loop, pass the optional `session` and `config` arguments to `predict_image()` (see [inference.py](inference.py)) to avoid reloading the ONNX model on each image.

## 6. Supported Classes & Practical Tips

- **Familiar (9 classes → `skip` when `score >= 0.47868`):** `cow`, `buffalo`, `goat`, `sheep`, `horse`, `pig`, `dog`, `cat`, `chicken`.
- **Unfamiliar (everything else → intended to `record`):** any animal outside those 9 classes. *(See [README.md](README.md) for the exact sealed miss rates at the 10% record budget.)*
- **Framing:** the model has no separate object detector; it letterboxes the whole frame to `128 × 128`. Results are cleanest when a single animal fills much of the frame.
- **Phone-to-webcam note:** glare, reflections, moiré patterns, and background clutter from a screen held up to a laptop webcam can lower `score` and trigger `"record"`. Saving the photo and passing the file directly is more reliable.

## 7. Optional: Tests, Limits & Evaluation

To run the test suite, model-limit checks, or notebook, install the full dependencies (`pip install -r requirements-dev.txt`):

```bash
# Verify parameter count, file sizes, MACs, and 1-thread CPU latency
python -m src.limits --cross-check --benchmark

# Run unit tests (limits, decision rules, split leakage, offline no-PyTorch inference)
python -m pytest -v

# View full results, curves, and smoke test
jupyter notebook notebook.ipynb
```

If you also download the dataset (`scripts/fetch_from_manifest.py`), you can re-run evaluation on the **familiar validation + tune** splits only:

```bash
python scripts/final_eval.py --dry-run
```

*(Results go to `scratch/final_eval_dry_run/`. Running `scripts/final_eval.py` without `--dry-run` is disabled once `results/sealed_eval.json` exists, since the sealed evaluation is single-shot. Full test-set precision, recall, F1, confusion matrix, and unfamiliar miss rates are in [README.md](README.md) and [results/sealed_eval.json](results/sealed_eval.json).)*
