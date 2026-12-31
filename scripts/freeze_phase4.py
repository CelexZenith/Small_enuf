"""Phase 4: score comparison, budget curve, final export, parity, limits, and local CPU timing.

Strictly uses familiar train/val and tune pools ONLY (never reads test or sealed).
Does NOT create the git `frozen` tag — human reviews and approves first.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.constants import FAMILIAR_CLASSES
from src.data import (
    DEFAULT_MANIFEST,
    ManifestDataset,
    ensure_eval_cache,
    filter_rows,
    load_manifest,
    make_loader,
)
from src.decision import compute_auroc, compute_class_means, compute_score, compute_threshold, decide_batch
from src.evaluate import collect_outputs, evaluate_open_set
from src.limits import MAX_WEIGHTS_BYTES, check_model_limits, cross_check_macs, get_cpu_name
from src.models import build_model
from src.preprocess import IMAGE_SIZE, preprocess_image
from src.train import export_model_bundle

BUDGETS = (0.01, 0.05, 0.10, 0.20)


def _plot_budget_tradeoff(
    val_scores: np.ndarray,
    tune_scores: np.ndarray,
    out_png: Path,
    title: str,
) -> Dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for b in BUDGETS:
        tau = compute_threshold(val_scores, budget=b)
        val_rec = float(np.mean(~decide_batch(val_scores, tau)))
        tune_miss = float(np.mean(decide_batch(tune_scores, tau)))
        rows.append({"budget": b, "tau": float(tau), "val_record_rate": val_rec, "tune_miss_rate": tune_miss})

    # Smooth curve across 1%..30%
    grid_b = np.linspace(0.01, 0.30, 60)
    grid_miss = [float(np.mean(decide_batch(tune_scores, compute_threshold(val_scores, budget=float(b))))) for b in grid_b]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(grid_b * 100.0, np.array(grid_miss) * 100.0, color="#2563eb", lw=2, label="Tune missed-unfamiliar rate")
    for r in rows:
        ax.scatter(r["budget"] * 100.0, r["tune_miss_rate"] * 100.0, color="#dc2626", zorder=5, s=48)
        ax.annotate(
            f"{int(r['budget']*100)}% budget\nmiss={r['tune_miss_rate']*100:.1f}%\nτ={r['tau']:.3f}",
            (r["budget"] * 100.0, r["tune_miss_rate"] * 100.0),
            textcoords="offset points",
            xytext=(8, -28 if r["budget"] >= 0.15 else 10),
            fontsize=8,
        )
    ax.set_xlabel("Unnecessary-record budget on familiar val (%)")
    ax.set_ylabel("Missed-unfamiliar rate on tune pool (%)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 31)
    ax.set_ylim(0, 102)
    ax.legend()
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return {"budgets": rows}


def _benchmark_runtimes(
    model_cpu: nn.Module,
    onnx_path: Path,
    sample_paths: List[Path],
    warmup: int = 20,
    runs: int = 200,
) -> Dict[str, Any]:
    cpu_name = get_cpu_name()
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    model_cpu.eval()

    # 1. Preprocessing only (NumPy + Pillow)
    t_pre = []
    for i in range(warmup):
        _ = preprocess_image(sample_paths[i % len(sample_paths)], size=IMAGE_SIZE)
    for i in range(runs):
        p = sample_paths[i % len(sample_paths)]
        t0 = time.perf_counter()
        arr = preprocess_image(p, size=IMAGE_SIZE)
        t_pre.append((time.perf_counter() - t0) * 1000.0)

    x_np = arr[None, ...].astype(np.float32)
    x_pt = torch.from_numpy(x_np)

    # 2. PyTorch forward only (1 thread)
    t_pt = []
    with torch.inference_mode():
        for _ in range(warmup):
            _ = model_cpu(x_pt)
        for _ in range(runs):
            t0 = time.perf_counter()
            _ = model_cpu(x_pt)
            t_pt.append((time.perf_counter() - t0) * 1000.0)

    # 3. ONNX Runtime forward only (1 thread)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    t_onnx = []
    for _ in range(warmup):
        _ = sess.run(None, {inp_name: x_np})
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = sess.run(None, {inp_name: x_np})
        t_onnx.append((time.perf_counter() - t0) * 1000.0)

    # 4. End-to-end (load + preprocess + ONNX forward)
    t_e2e = []
    for i in range(warmup):
        xi = preprocess_image(sample_paths[i % len(sample_paths)], size=IMAGE_SIZE)[None, ...]
        _ = sess.run(None, {inp_name: xi})
    for i in range(runs):
        p = sample_paths[i % len(sample_paths)]
        t0 = time.perf_counter()
        xi = preprocess_image(p, size=IMAGE_SIZE)[None, ...]
        _ = sess.run(None, {inp_name: xi})
        t_e2e.append((time.perf_counter() - t0) * 1000.0)

    torch.set_num_threads(prev_threads)

    def _stats(vals: List[float]) -> Dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
        return {
            "mean_ms": round(float(a.mean()), 3),
            "median_ms": round(float(np.median(a)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
        }

    return {
        "cpu_name": cpu_name,
        "threads": 1,
        "batch_size": 1,
        "warmup": warmup,
        "runs": runs,
        "preprocess_ms": _stats(t_pre),
        "pytorch_forward_ms": _stats(t_pt),
        "onnx_forward_ms": _stats(t_onnx),
        "end_to_end_onnx_ms": _stats(t_e2e),
    }


def main() -> int:
    device = torch.device("cpu")
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load summaries for score comparison table (no test/sealed touched).
    compare_runs = ["a0_seed42", "a4_seed42", "b2_seed42", "c1_seed42", "c1_seed43", "c1_seed44"]
    score_table: Dict[str, Any] = {}
    print("=== Phase 4 Score Comparison (familiar val vs tune, 10% record budget) ===")
    for rid in compare_runs:
        s = json.loads((results_dir / f"{rid}_summary.json").read_text(encoding="utf-8"))
        os_res = s["open_set_val_vs_tune"]
        score_table[rid] = {
            "val_macro_f1": s["val"]["macro_f1"],
            "night_val_macro_f1": s["night_val"]["macro_f1"],
            "temperature": os_res["temperature"],
            "nll_before": os_res["nll_before"],
            "nll_after": os_res["nll_after"],
            "ece_before": os_res["ece_before"],
            "ece_after": os_res["ece_after"],
            "best_method": os_res["best_method"],
            "methods": os_res["methods"],
        }
        bm = os_res["methods"][os_res["best_method"]]
        cos = os_res["methods"]["cosine"]
        print(
            f"  {rid:<11} | val_f1={s['val']['macro_f1']:.4f} night_f1={s['night_val']['macro_f1']:.4f} "
            f"| best={os_res['best_method']:<8} AUROC={bm['auroc']:.4f} miss={bm['miss_rate']:.4f} "
            f"| cosine AUROC={cos['auroc']:.4f} miss={cos['miss_rate']:.4f} pc_miss={cos['per_class_tau_miss_rate']:.4f}"
        )

    # Selected run strictly by PLAN.md section 7:
    # C1 won seed=42 (eligible within 2 pts of B2 0.6808, lowest tune_miss 0.6970 vs 0.7145).
    # Among C1 seeds (42, 43, 44), C1_seed44 has highest clean val_macro_f1 (0.6709).
    selected_run = "C1_seed44"
    ckpt_path = REPO_ROOT / "models" / "runs" / selected_run / "best.pt"
    print(f"\nSelected final model: {selected_run} ({ckpt_path.relative_to(REPO_ROOT).as_posix()})")

    # Recompute exact train class means, val scores, and tune scores (never reads test or sealed).
    manifest_rows = load_manifest(DEFAULT_MANIFEST)
    train_rows = filter_rows(manifest_rows, "familiar", "train")
    val_rows = filter_rows(manifest_rows, "familiar", "val")
    tune_rows = filter_rows(manifest_rows, "tune", "tune")
    path_map = ensure_eval_cache(train_rows + val_rows + tune_rows)

    train_loader = make_loader(ManifestDataset(train_rows, path_map=path_map, has_familiar_labels=True), batch_size=128)
    val_loader = make_loader(ManifestDataset(val_rows, path_map=path_map, has_familiar_labels=True), batch_size=128)
    tune_loader = make_loader(ManifestDataset(tune_rows, path_map=path_map, has_familiar_labels=False), batch_size=128)

    model = build_model("mobilenet_v3_small_slim", num_classes=len(FAMILIAR_CLASSES), pretrained=False, dropout=0.2)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    model.eval()

    print("Computing exact train/val/tune outputs on local CPU...")
    train_out = collect_outputs(model, train_loader, device)
    val_out = collect_outputs(model, val_loader, device)
    tune_out = collect_outputs(model, tune_loader, device)

    open_set = evaluate_open_set(
        val_out,
        tune_out,
        train_features=train_out["features"],
        train_labels=train_out["labels"],
        num_classes=len(FAMILIAR_CLASSES),
        budget=0.10,
    )
    best_method = open_set["best_method"]
    bm = open_set["methods"][best_method]
    print(f"Recomputed {selected_run}: best_method={best_method}, AUROC={bm['auroc']:.4f}, tau={bm['tau']:.5f}, miss@10%={bm['miss_rate']:.4f}, pc_miss@10%={bm['per_class_tau_miss_rate']:.4f}")
    print(f"  per-class tau kept? {'YES' if bm['per_class_tau_miss_rate'] < bm['miss_rate'] else 'NO (did not lower tune miss rate)'}")

    # Budget trade-off curve (1%, 5%, 10%, 20%)
    class_means = np.asarray(open_set["class_means"], dtype=np.float32) if open_set["class_means"] is not None else None
    t_use = float(bm["temperature"])
    val_scores = compute_score(val_out["logits"], best_method, temperature=t_use, features=val_out["features"], class_means=class_means)
    tune_scores = compute_score(tune_out["logits"], best_method, temperature=t_use, features=tune_out["features"], class_means=class_means)
    budget_info = _plot_budget_tradeoff(
        val_scores,
        tune_scores,
        results_dir / "phase4_budget_tradeoff.png",
        title=f"{selected_run} ({best_method}): Record Budget vs Tune Miss Rate",
    )
    print("Budget trade-off (val -> tune):")
    for b in budget_info["budgets"]:
        print(f"  budget={int(b['budget']*100):2d}% | tau={b['tau']:.4f} | val_record={b['val_record_rate']:.4f} | tune_miss={b['tune_miss_rate']:.4f}")

    # Export non-provisional frozen candidate bundle (NO git tag yet!).
    decision_cfg = export_model_bundle(
        model,
        ckpt_path=ckpt_path,
        decision_info=open_set,
        out_dir=REPO_ROOT / "models",
        provisional=False,
        run_name=selected_run,
    )

    # Extra feature parity check for cosine scoring!
    final_onnx = REPO_ROOT / "models" / "final.onnx"
    final_pt = REPO_ROOT / "models" / "final.pt"
    if best_method == "cosine":
        sess = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
        inp_name = sess.get_inputs()[0].name
        rng = np.random.default_rng(42)
        max_feat_diff = 0.0
        for _ in range(5):
            x_np = rng.normal(0.0, 1.0, size=(1, 3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
            with torch.inference_mode():
                pt_feats = model.forward_features(torch.from_numpy(x_np)).numpy()
            onnx_feats = sess.run(None, {inp_name: x_np})[1]
            max_feat_diff = max(max_feat_diff, float(np.max(np.abs(pt_feats - onnx_feats))))
        print(f"  [parity] ONNX vs PyTorch penultimate features max_diff={max_feat_diff:.2e}")
        if max_feat_diff >= 1e-4:
            raise RuntimeError(f"Feature parity failed: {max_feat_diff}")
        decision_cfg["onnx_feature_parity_max_diff"] = float(max_feat_diff)
        (REPO_ROOT / "models" / "decision.json").write_text(json.dumps(decision_cfg, indent=2), encoding="utf-8")

    # Cross-check hard limits + MACs on saved files (including extra_params for cosine class means).
    extra_params = int(decision_cfg["extra_params"])
    lim_pt = check_model_limits(model, file_path=final_pt, extra_params=extra_params)
    lim_onnx = check_model_limits(model, file_path=final_onnx, extra_params=extra_params)
    mac_cc = cross_check_macs(model)
    print(
        f"\nSaved limits check (incl. {extra_params} class-mean params): "
        f"params={lim_pt['params']:,}, pt={lim_pt['file_bytes']:,} B ({lim_pt['file_mib']:.2f} MiB), "
        f"onnx={lim_onnx['file_bytes']:,} B ({lim_onnx['file_mib']:.2f} MiB), "
        f"MACs={mac_cc['src_limits']:,} (thop={mac_cc['thop']:,}, ptflops={mac_cc['ptflops']:,}), "
        f"PASS={lim_pt['passed'] and lim_onnx['passed']}"
    )

    # Local 1-thread CPU latency (preprocessing, PyTorch, ONNX, end-to-end)
    sample_paths = sorted((REPO_ROOT / "samples").glob("*.jpg"))
    latency = _benchmark_runtimes(model, final_onnx, sample_paths, warmup=20, runs=200)
    print("\nLocal 1-thread CPU latency (20 warmup, 200 timed):")
    print(f"  CPU: {latency['cpu_name']}")
    print(f"  preprocess only     : {latency['preprocess_ms']}")
    print(f"  PyTorch forward only: {latency['pytorch_forward_ms']}")
    print(f"  ONNX forward only   : {latency['onnx_forward_ms']}")
    print(f"  End-to-end (ONNX)   : {latency['end_to_end_onnx_ms']}")

    out_report = {
        "selected_run": selected_run,
        "selection_rule": "PLAN.md section 7: among eligible seed=42 runs within 2 pts of best val_macro_f1 (B2=0.6808), C1 had lowest tune_miss@10% (0.6970 vs 0.7145); among C1 seeds 42/43/44, C1_seed44 had highest val_macro_f1 (0.6709).",
        "score_comparison": score_table,
        "recomputed_selected_open_set": {k: v for k, v in open_set.items() if k != "class_means"},
        "budget_tradeoff": budget_info,
        "limits_pt": lim_pt,
        "limits_onnx": lim_onnx,
        "mac_cross_check": mac_cc,
        "latency": latency,
    }
    (results_dir / "phase4_freeze_report.json").write_text(json.dumps(out_report, indent=2), encoding="utf-8")
    print("\nWrote results/phase4_freeze_report.json and results/phase4_budget_tradeoff.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
