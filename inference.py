"""Offline camera-side inference using ONNX Runtime, NumPy, and Pillow ONLY.

Never imports PyTorch. Prints one JSON line per image and fails safe ("record")
on low scores, NaN/Inf values, unreadable files, or runtime errors.

Usage:
    python inference.py samples/example.jpg [samples/other.png ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import onnxruntime as ort

from src.constants import FAMILIAR_CLASSES
from src.decision import compute_score, decide, softmax
from src.preprocess import IMAGE_SIZE, preprocess_image

DEFAULT_MODEL_PATH = Path("models/final.onnx")
DEFAULT_DECISION_PATH = Path("models/decision.json")


def _load_config(decision_path: Path) -> Dict[str, Any]:
    with decision_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg


def _create_session(model_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(model_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def _fail_safe_result(image_str: str) -> Dict[str, Any]:
    return {
        "image": image_str,
        "prediction": "unfamiliar",
        "nearest_class": None,
        "confidence": 0.0,
        "score": None,
        "decision": "record",
    }


def predict_image(
    image_path: str | Path,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    decision_path: str | Path = DEFAULT_DECISION_PATH,
    session: ort.InferenceSession | None = None,
    config: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run offline CPU inference on one image and return a JSON-serializable result dict."""
    p = Path(image_path)
    image_str = p.as_posix()

    try:
        cfg = _load_config(Path(decision_path)) if config is None else config
        sess = _create_session(Path(model_path)) if session is None else session

        classes: Sequence[str] = cfg.get("classes", FAMILIAR_CLASSES)
        image_size = int(cfg.get("image_size", IMAGE_SIZE))
        score_method = str(cfg.get("score_type", "msp"))
        temperature = float(cfg.get("temperature", 1.0))
        tau_global = float(cfg["tau"])
        per_class_tau = cfg.get("per_class_tau")
        class_means_raw = cfg.get("class_means")
        class_means = None if class_means_raw is None else np.asarray(class_means_raw, dtype=np.float32)

        x = preprocess_image(p, size=image_size)
        if not np.all(np.isfinite(x)):
            return _fail_safe_result(image_str)

        inp_name = sess.get_inputs()[0].name
        outputs = sess.run(None, {inp_name: x[None, ...]})
        logits = np.asarray(outputs[0], dtype=np.float64)[0]
        if logits.ndim != 1 or logits.shape[0] != len(classes) or not np.all(np.isfinite(logits)):
            return _fail_safe_result(image_str)

        features = None
        if len(outputs) > 1:
            features = np.asarray(outputs[1], dtype=np.float64)[0]

        probs = softmax(logits, temperature=temperature, axis=-1)
        nearest_idx = int(np.argmax(probs))
        nearest_class = str(classes[nearest_idx])
        confidence = float(probs[nearest_idx])

        score_val = float(
            np.asarray(
                compute_score(
                    logits=logits,
                    method=score_method,
                    temperature=temperature,
                    features=features,
                    class_means=class_means,
                )
            ).reshape(-1)[0]
        )

        if not (math.isfinite(confidence) and math.isfinite(score_val)):
            return _fail_safe_result(image_str)

        confidence = max(0.0, min(1.0, confidence))
        tau = float(per_class_tau[nearest_class]) if isinstance(per_class_tau, dict) and nearest_class in per_class_tau else tau_global
        decision = decide(score_val, tau)
        prediction = nearest_class if decision == "skip" else "unfamiliar"

        return {
            "image": image_str,
            "prediction": prediction,
            "nearest_class": nearest_class,
            "confidence": round(confidence, 6),
            "score": round(score_val, 6),
            "decision": decision,
        }
    except Exception:
        return _fail_safe_result(image_str)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Classify animal image(s) offline via ONNX Runtime.")
    parser.add_argument("images", nargs="+", help="Path(s) to input image(s).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to ONNX model.")
    parser.add_argument("--decision", type=Path, default=DEFAULT_DECISION_PATH, help="Path to decision.json.")
    args = parser.parse_args(argv)

    cfg: Dict[str, Any] | None = None
    sess: ort.InferenceSession | None = None
    try:
        cfg = _load_config(args.decision)
        sess = _create_session(args.model)
    except Exception:
        cfg = None
        sess = None

    for img_path in args.images:
        if sess is None or cfg is None:
            result = _fail_safe_result(Path(img_path).as_posix())
        else:
            result = predict_image(img_path, session=sess, config=cfg)
        sys.stdout.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
