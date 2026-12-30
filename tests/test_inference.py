"""Tests for offline ONNX inference contract, no-PyTorch guarantee, and parity."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from PIL import Image

from src.constants import FAMILIAR_CLASSES
from src.models import build_model
from src.preprocess import preprocess_image

REPO_ROOT = Path(__file__).resolve().parent.parent


def _export_temp_onnx(tmp_path: Path, model_name: str = "baseline_cnn") -> tuple[torch.nn.Module, Path, Path]:
    torch.manual_seed(0)
    model = build_model(model_name, num_classes=len(FAMILIAR_CLASSES), pretrained=False).eval()
    dummy = torch.randn(1, 3, 128, 128, dtype=torch.float32)

    onnx_path = tmp_path / "model.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamo=False,
    )

    decision_path = tmp_path / "decision.json"
    decision_cfg = {
        "classes": list(FAMILIAR_CLASSES),
        "image_size": 128,
        "score_type": "temp_msp",
        "temperature": 1.2,
        "tau": 0.5,
    }
    decision_path.write_text(json.dumps(decision_cfg), encoding="utf-8")
    return model, onnx_path, decision_path


@pytest.mark.parametrize("model_name", ["baseline_cnn", "mobilenet_v3_small_slim"])
def test_pytorch_onnx_logits_parity(tmp_path: Path, model_name: str) -> None:
    model, onnx_path, _ = _export_temp_onnx(tmp_path, model_name=model_name)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name

    rng = np.random.default_rng(123)
    for _ in range(3):
        x_np = rng.normal(0.0, 1.0, size=(1, 3, 128, 128)).astype(np.float32)
        with torch.inference_mode():
            pt_logits = model(torch.from_numpy(x_np)).numpy()
        onnx_logits = sess.run(None, {inp_name: x_np})[0]
        max_diff = float(np.max(np.abs(pt_logits - onnx_logits)))
        assert max_diff < 1e-4, f"{model_name} parity diff {max_diff} >= 1e-4"


def test_offline_inference_subprocess_no_torch_and_modes(tmp_path: Path) -> None:
    _, onnx_path, decision_path = _export_temp_onnx(tmp_path, model_name="baseline_cnn")

    rgb_path = tmp_path / "rgb.png"
    grey_path = tmp_path / "grey.png"
    rgba_path = tmp_path / "rgba.png"
    bad_path = tmp_path / "corrupt.png"
    empty_torch_home = tmp_path / "empty_torch_home"
    empty_torch_home.mkdir()

    Image.fromarray(np.full((150, 100, 3), 120, dtype=np.uint8), mode="RGB").save(rgb_path)
    Image.fromarray(np.full((80, 160), 90, dtype=np.uint8), mode="L").save(grey_path)
    rgba = np.full((100, 100, 4), 200, dtype=np.uint8)
    rgba[:50, :50, 3] = 0
    Image.fromarray(rgba, mode="RGBA").save(rgba_path)
    bad_path.write_bytes(b"not-a-valid-image")

    # Run inference.py in a clean subprocess with network sockets blocked and torch absent.
    runner = f"""
import socket, sys
def _block(*args, **kwargs):
    raise RuntimeError("network disabled")
socket.socket = _block
sys.path.insert(0, {str(REPO_ROOT)!r})
import inference
rc = inference.main([
    "--model", {str(onnx_path)!r},
    "--decision", {str(decision_path)!r},
    {str(rgb_path)!r},
    {str(grey_path)!r},
    {str(rgba_path)!r},
    {str(bad_path)!r},
])
assert rc == 0
assert "torch" not in sys.modules, "PyTorch was imported by inference.py!"
assert "torchvision" not in sys.modules, "torchvision was imported by inference.py!"
"""
    env = os.environ.copy()
    env["TORCH_HOME"] = str(empty_torch_home)
    proc = subprocess.run(
        [sys.executable, "-c", runner],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        cwd=str(REPO_ROOT),
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    lines = [ln for ln in proc.stdout.strip().splitlines() if ln]
    assert len(lines) == 4
    expected_keys = {"image", "prediction", "nearest_class", "confidence", "score", "decision"}
    for idx, line in enumerate(lines):
        row = json.loads(line)
        assert set(row.keys()) == expected_keys
        assert 0.0 <= row["confidence"] <= 1.0
        assert row["decision"] in ("skip", "record")
        if idx < 3:
            assert row["nearest_class"] in FAMILIAR_CLASSES
            assert row["prediction"] == (row["nearest_class"] if row["decision"] == "skip" else "unfamiliar")
            assert isinstance(row["score"], (int, float))
        else:
            # Corrupt image must fail safe to record.
            assert row["decision"] == "record"
            assert row["prediction"] == "unfamiliar"


def test_preprocess_image_shape_and_dtype(tmp_path: Path) -> None:
    p = tmp_path / "sample.jpg"
    Image.fromarray(np.full((64, 192, 3), 255, dtype=np.uint8), mode="RGB").save(p)
    arr = preprocess_image(p, size=128)
    assert arr.shape == (3, 128, 128)
    assert arr.dtype == np.float32
    assert np.all(np.isfinite(arr))
