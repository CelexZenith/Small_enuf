"""Hard camera-budget checks, MAC cross-checking, and 1-thread CPU timing.

Run as:
    python -m src.limits
    python -m src.limits --cross-check
    python -m src.limits --model mobilenet_v3_small_slim --file models/final.pt
"""

from __future__ import annotations

import argparse
import copy
import io
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.models import FAMILIAR_CLASSES, MODEL_NAMES, build_model

MAX_IMAGE_SIZE: int = 128
MAX_PARAMS: int = 1_000_000
MAX_WEIGHTS_BYTES: int = 5 * 1024 * 1024  # 5 MiB = 5,242,880 bytes
MAX_MACS: int = 100_000_000


def get_cpu_name() -> str:
    """Return a human-readable CPU model string (Windows registry fallback safe in sandbox)."""
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if name:
                    return str(name).strip()
        except OSError:
            pass
    name = platform.processor().strip()
    return name or "unknown CPU"


def count_params(model: nn.Module, extra_params: int = 0) -> int:
    """Count ALL parameters (including frozen ones) plus any external stored parameters."""
    total = sum(p.numel() for p in model.parameters())
    return int(total + extra_params)


def measure_state_dict_bytes(
    model: nn.Module,
    dtype: torch.dtype | None = None,
) -> Dict[str, int]:
    """Measure serialized state_dict sizes without zip compression.

    Reports legacy uncompressed pickle format (`_use_new_zipfile_serialization=False`),
    PyTorch default `ZIP_STORED` container, and raw tensor payload bytes.
    """
    state = {}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype=dtype)
        state[k] = t

    raw_bytes = sum(t.numel() * t.element_size() for t in state.values())

    legacy_buf = io.BytesIO()
    torch.save(state, legacy_buf, _use_new_zipfile_serialization=False)
    legacy_bytes = legacy_buf.tell()

    zip_buf = io.BytesIO()
    torch.save(state, zip_buf, _use_new_zipfile_serialization=True)
    zip_stored_bytes = zip_buf.tell()

    return {
        "raw_bytes": int(raw_bytes),
        "legacy_bytes": int(legacy_bytes),
        "zip_stored_bytes": int(zip_stored_bytes),
        "max_bytes": int(max(legacy_bytes, zip_stored_bytes)),
    }


def count_macs(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
) -> int:
    """Count Conv2d and Linear multiply-accumulate operations (MACs) for one forward pass."""
    macs = 0
    handles = []

    def _conv_hook(module: nn.Conv2d, _inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs
        batch, out_c, out_h, out_w = out.shape
        k_h, k_w = module.kernel_size if isinstance(module.kernel_size, tuple) else (module.kernel_size, module.kernel_size)
        macs_per_pos = out_c * (module.in_channels // module.groups) * k_h * k_w
        macs += int(batch * out_h * out_w * macs_per_pos)

    def _linear_hook(module: nn.Linear, inp: tuple, out: torch.Tensor) -> None:
        nonlocal macs
        x = inp[0]
        tokens = int(x.numel() // x.shape[-1])
        macs += int(tokens * module.in_features * module.out_features)

    was_training = model.training
    model.eval()
    try:
        for m in model.modules():
            if isinstance(m, nn.Conv2d):
                handles.append(m.register_forward_hook(_conv_hook))
            elif isinstance(m, nn.Linear):
                handles.append(m.register_forward_hook(_linear_hook))

        dummy = torch.zeros(input_shape, dtype=torch.float32)
        with torch.inference_mode():
            model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return int(macs)


def cross_check_macs(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
) -> Dict[str, Any]:
    """Cross-check src.limits MAC count against optional dev tools thop and ptflops."""
    ours = count_macs(model, input_shape=input_shape)
    out: Dict[str, Any] = {"src_limits": ours, "thop": None, "ptflops": None}

    try:
        from thop import profile  # type: ignore[import-untyped]

        m_copy = copy.deepcopy(model).cpu().eval()
        dummy = torch.zeros(input_shape, dtype=torch.float32)
        with torch.inference_mode():
            thop_macs, _ = profile(m_copy, inputs=(dummy,), verbose=False)
        out["thop"] = int(round(float(thop_macs)))
    except ImportError:
        out["thop_error"] = "thop not installed"

    try:
        from ptflops import get_model_complexity_info  # type: ignore[import-untyped]

        m_copy = copy.deepcopy(model).cpu().eval()
        _, c, h, w = input_shape
        with torch.inference_mode():
            ptflops_macs, _ = get_model_complexity_info(
                m_copy,
                (c, h, w),
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False,
            )
        out["ptflops"] = int(round(float(ptflops_macs)))
    except ImportError:
        out["ptflops_error"] = "ptflops not installed"

    return out


def benchmark_cpu(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
    warmup: int = 20,
    runs: int = 200,
) -> Dict[str, Any]:
    """Benchmark 1-thread CPU batch-1 forward latency."""
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    was_training = model.training
    model.cpu().eval()
    dummy = torch.randn(input_shape, dtype=torch.float32)
    times_ms = []
    try:
        with torch.inference_mode():
            for _ in range(warmup):
                _ = model(dummy)
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model(dummy)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        model.train(was_training)
        torch.set_num_threads(prev_threads)

    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "cpu_name": get_cpu_name(),
        "warmup": warmup,
        "runs": runs,
        "mean_ms": float(arr.mean()),
        "median_ms": float(np.median(arr)),
        "p95_ms": float(np.percentile(arr, 95)),
    }


def check_model_limits(
    model: nn.Module,
    input_shape: Tuple[int, int, int, int] = (1, 3, MAX_IMAGE_SIZE, MAX_IMAGE_SIZE),
    file_path: Path | None = None,
    extra_params: int = 0,
    run_benchmark: bool = False,
    warmup: int = 20,
    runs: int = 200,
) -> Dict[str, Any]:
    """Evaluate all PLAN.md section 1 hard limits for a model."""
    _, _, h, w = input_shape
    params = count_params(model, extra_params=extra_params)
    sizes = measure_state_dict_bytes(model, dtype=torch.float32)
    macs = count_macs(model, input_shape=input_shape)

    file_bytes: int | None = None
    if file_path is not None:
        file_bytes = int(Path(file_path).stat().st_size)

    checks = {
        "input_size": h <= MAX_IMAGE_SIZE and w <= MAX_IMAGE_SIZE and input_shape[0] == 1,
        "params": params <= MAX_PARAMS,
        "state_dict_bytes": sizes["max_bytes"] <= MAX_WEIGHTS_BYTES,
        "macs": macs <= MAX_MACS,
    }
    if file_bytes is not None:
        checks["file_bytes"] = file_bytes <= MAX_WEIGHTS_BYTES

    result: Dict[str, Any] = {
        "input_shape": list(input_shape),
        "params": params,
        "extra_params": extra_params,
        "raw_bytes": sizes["raw_bytes"],
        "legacy_bytes": sizes["legacy_bytes"],
        "zip_stored_bytes": sizes["zip_stored_bytes"],
        "state_dict_bytes": sizes["max_bytes"],
        "state_dict_mib": sizes["max_bytes"] / (1024 * 1024),
        "file_bytes": file_bytes,
        "file_mib": None if file_bytes is None else file_bytes / (1024 * 1024),
        "macs": macs,
        "checks": checks,
        "passed": all(checks.values()),
    }
    if run_benchmark:
        result["cpu"] = benchmark_cpu(model, input_shape=input_shape, warmup=warmup, runs=runs)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check PLAN.md hard limits for project models.")
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Single model to check (one of {MODEL_NAMES}). Defaults to all four.",
    )
    parser.add_argument("--num-classes", type=int, default=len(FAMILIAR_CLASSES))
    parser.add_argument("--file", type=Path, default=None, help="Optional saved .pt/.onnx file to check <= 5 MiB.")
    parser.add_argument("--extra-params", type=int, default=0, help="Extra stored parameters (e.g. class means).")
    parser.add_argument("--cross-check", action="store_true", help="Cross-check MACs with thop and ptflops.")
    parser.add_argument("--benchmark", action="store_true", help="Run 1-thread CPU timing (20 warmup, 200 timed).")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=200)
    args = parser.parse_args(argv)

    names = [args.model] if args.model else list(MODEL_NAMES)
    if args.benchmark:
        print(f"CPU: {get_cpu_name()} (1 thread, batch=1, warmup={args.warmup}, runs={args.runs})")

    header = (
        f"{'Model':<25} {'Params':>10} {'FP32 MiB':>9} {'MACs':>12} "
        f"{'CPU ms (mean/med/p95)':>23} {'Status':>7}"
    )
    if not args.benchmark:
        header = f"{'Model':<25} {'Params':>10} {'FP32 MiB':>9} {'MACs':>12} {'Status':>7}"
    print(header)
    print("-" * len(header))

    all_passed = True
    for name in names:
        model = build_model(name, num_classes=args.num_classes, pretrained=False)
        res = check_model_limits(
            model,
            file_path=args.file if args.model else None,
            extra_params=args.extra_params,
            run_benchmark=args.benchmark,
            warmup=args.warmup,
            runs=args.runs,
        )
        status = "PASS" if res["passed"] else "FAIL"
        all_passed = all_passed and res["passed"]
        if args.benchmark:
            cpu = res["cpu"]
            cpu_str = f"{cpu['mean_ms']:.2f}/{cpu['median_ms']:.2f}/{cpu['p95_ms']:.2f}"
            print(
                f"{name:<25} {res['params']:>10,} {res['state_dict_mib']:>9.2f} "
                f"{res['macs']:>12,} {cpu_str:>23} {status:>7}"
            )
        else:
            print(
                f"{name:<25} {res['params']:>10,} {res['state_dict_mib']:>9.2f} "
                f"{res['macs']:>12,} {status:>7}"
            )
        if res["file_bytes"] is not None:
            f_ok = "PASS" if res["checks"]["file_bytes"] else "FAIL"
            print(
                f"  saved file: {args.file.as_posix()} -> {res['file_bytes']:,} bytes "
                f"({res['file_mib']:.2f} MiB) [{f_ok}]"
            )
        if args.cross_check:
            cc = cross_check_macs(model)
            thop_str = f"{cc['thop']:,}" if cc["thop"] is not None else cc.get("thop_error", "n/a")
            ptf_str = f"{cc['ptflops']:,}" if cc["ptflops"] is not None else cc.get("ptflops_error", "n/a")
            print(f"  MAC cross-check -> src.limits: {cc['src_limits']:,} | thop: {thop_str} | ptflops: {ptf_str}")
            for tool in ("thop", "ptflops"):
                if cc[tool] is not None and cc[tool] > MAX_MACS:
                    print(f"  FAIL: {tool} reports MACs > {MAX_MACS:,}")
                    all_passed = False

    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
