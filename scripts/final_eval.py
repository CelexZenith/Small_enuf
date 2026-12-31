"""Single-shot final evaluation on the frozen model (PLAN.md sections 8 & 9).

SAFETY:
  - Refuses to run if results/sealed_eval.json already exists (unless --dry-run).
  - --dry-run uses familiar validation + tune images ONLY, writes ONLY to
    scratch/final_eval_dry_run/, and NEVER opens test or sealed images.
  - Real run evaluates familiar test + sealed ONCE, saving per-image scores,
    A0 vs final comparison, confusion matrix, per-class unnecessary-record rate,
    per-sealed-class miss rates with bootstrap 95% CIs, miss rate by source,
    AUROC, FPR@95TPR, score histogram, Grad-CAM mistakes, confused mistakes,
    and the full synthetic degradation sweep (section 9).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.constants import FAMILIAR_CLASSES, SEALED_CLASSES, TUNE_CLASSES
from src.data import CLASS_TO_IDX, DEFAULT_MANIFEST, load_manifest
from src.decision import (
    compute_auroc,
    compute_class_means,
    compute_fpr_at_tpr,
    compute_score,
    decide_batch,
    softmax,
)
from src.degrade import DEGRADATION_NAMES, apply_degradation
from src.gradcam import save_gradcam_panel
from src.limits import check_model_limits, get_cpu_name
from src.models import build_model
from src.preprocess import IMAGE_SIZE, letterbox_rgb, preprocess_pil

MODELS_DIR = REPO_ROOT / "models"
RESULTS_DIR = REPO_ROOT / "results"
SEALED_JSON = RESULTS_DIR / "sealed_eval.json"


def _bootstrap_ci(
    indicators: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Bootstrap 95% confidence interval for a binary rate."""
    arr = np.asarray(indicators, dtype=np.float64)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return lo, hi


@torch.inference_mode()
def _run_model_on_rows(
    model: nn.Module,
    rows: Sequence[dict],
    condition: str = "clean",
    batch_size: int = 128,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run model once over rows using src.preprocess.preprocess_pil (single source of truth)."""
    model.eval()
    device = next(model.parameters()).device
    logits_list: List[np.ndarray] = []
    feats_list: List[np.ndarray] = []

    buf: List[np.ndarray] = []
    for r in rows:
        abs_p = REPO_ROOT / r["path"]
        with Image.open(abs_p) as im:
            if condition != "clean":
                im = apply_degradation(im, condition=condition, seed=seed, key=r["sha1"])
            arr = preprocess_pil(im, size=IMAGE_SIZE)
        buf.append(arr)
        if len(buf) >= batch_size:
            x = torch.from_numpy(np.stack(buf, axis=0)).to(device)
            feats = model.forward_features(x)
            logits = model.classifier(feats)
            logits_list.append(logits.float().cpu().numpy())
            feats_list.append(feats.float().cpu().numpy())
            buf.clear()

    if buf:
        x = torch.from_numpy(np.stack(buf, axis=0)).to(device)
        feats = model.forward_features(x)
        logits = model.classifier(feats)
        logits_list.append(logits.float().cpu().numpy())
        feats_list.append(feats.float().cpu().numpy())

    return np.concatenate(logits_list, axis=0), np.concatenate(feats_list, axis=0)


def _load_frozen_model_and_cfg(models_dir: Path) -> Tuple[nn.Module, Dict[str, Any], np.ndarray | None]:
    cfg = json.loads((models_dir / "decision.json").read_text(encoding="utf-8"))
    state = torch.load(models_dir / "final.pt", map_location="cpu", weights_only=True)
    class_means = None
    if "class_means" in state:
        class_means = state.pop("class_means").cpu().numpy().astype(np.float32)
    elif cfg.get("class_means") is not None:
        class_means = np.asarray(cfg["class_means"], dtype=np.float32)

    model_name = "mobilenet_v3_small_slim"
    if str(cfg.get("run", "")).upper().startswith("A0"):
        model_name = "baseline_cnn"
    model = build_model(model_name, num_classes=len(FAMILIAR_CLASSES), pretrained=False)
    model.load_state_dict(state)
    model.eval()
    return model, cfg, class_means


def _load_a0_baseline(train_rows: Sequence[dict], val_rows: Sequence[dict]) -> Tuple[nn.Module, Dict[str, Any], np.ndarray]:
    """Load local A0_seed42 checkpoint and derive its val-only tau (never uses test/sealed)."""
    ckpt = REPO_ROOT / "models" / "runs" / "A0_seed42" / "best.pt"
    summary = json.loads((RESULTS_DIR / "a0_seed42_summary.json").read_text(encoding="utf-8"))
    model = build_model("baseline_cnn", num_classes=len(FAMILIAR_CLASSES), pretrained=False, dropout=0.0)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()

    # Exact train class means and val-only 10% tau using A0's chosen score type from validation.
    os_res = summary["open_set_val_vs_tune"]
    score_type = str(os_res["best_method"])
    t_use = float(os_res["methods"][score_type]["temperature"])
    tr_logits, tr_feats = _run_model_on_rows(model, train_rows, condition="clean")
    tr_labels = np.array([CLASS_TO_IDX[r["label"]] for r in train_rows], dtype=np.int64)
    c_means = compute_class_means(tr_feats, tr_labels, num_classes=len(FAMILIAR_CLASSES))
    va_logits, va_feats = _run_model_on_rows(model, val_rows, condition="clean")
    va_scores = compute_score(va_logits, score_type, temperature=t_use, features=va_feats, class_means=c_means)
    tau = float(np.quantile(va_scores[np.isfinite(va_scores)], 0.10))
    cfg = {"run": "A0_seed42", "score_type": score_type, "temperature": t_use, "tau": tau}
    return model, cfg, c_means


def _plot_confusion_matrix(cm: np.ndarray, out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(FAMILIAR_CLASSES)))
    ax.set_yticks(range(len(FAMILIAR_CLASSES)))
    ax.set_xticklabels(FAMILIAR_CLASSES, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(FAMILIAR_CLASSES, fontsize=9)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)

    thresh = cm.max() * 0.5 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > thresh else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _plot_score_histogram(
    fam_scores: np.ndarray,
    unf_scores: np.ndarray,
    tau: float,
    score_type: str,
    unf_label: str,
    out_png: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    bins = np.linspace(min(float(np.min(fam_scores)), float(np.min(unf_scores))), max(float(np.max(fam_scores)), float(np.max(unf_scores))), 40)
    ax.hist(fam_scores, bins=bins, alpha=0.55, density=True, label=f"Familiar ({len(fam_scores)})", color="#2563eb")
    ax.hist(unf_scores, bins=bins, alpha=0.55, density=True, label=f"{unf_label} ({len(unf_scores)})", color="#dc2626")
    ax.axvline(tau, color="black", linestyle="--", lw=2, label=f"τ = {tau:.4f} (10% budget)")
    ax.set_xlabel(f"Familiarity score ({score_type}) — higher = more familiar")
    ax.set_ylabel("Density")
    ax.set_title(f"Score Distribution: Familiar vs {unf_label}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _plot_per_class_record_rate(per_cls: Dict[str, float], avg_rate: float, out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(per_cls.keys())
    vals = [per_cls[k] * 100.0 for k in labels]
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    bars = ax.bar(labels, vals, color="#3b82f6", alpha=0.85)
    ax.axhline(avg_rate * 100.0, color="#dc2626", linestyle="--", lw=1.8, label=f"Overall avg ({avg_rate*100:.1f}%)")
    for b, v in zip(bars, vals):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            v + 0.6,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
        )
    ax.set_ylabel("Unnecessary-record rate (%)")
    ax.set_title(title)
    ax.set_ylim(0, max(25.0, max(vals) + 6.0))
    ax.tick_params(axis="x", rotation=25)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _plot_sealed_miss_ci(per_cls: Dict[str, Dict[str, Any]], avg_miss: float, out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(per_cls.keys())
    means = np.array([per_cls[k]["miss_rate"] * 100.0 for k in labels])
    err_lo = means - np.array([per_cls[k]["ci95_low"] * 100.0 for k in labels])
    err_hi = np.array([per_cls[k]["ci95_high"] * 100.0 for k in labels]) - means
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.bar(labels, means, yerr=[err_lo, err_hi], capsize=6, color="#ef4444", alpha=0.82)
    ax.axhline(avg_miss * 100.0, color="black", linestyle="--", lw=1.6, label=f"Overall avg ({avg_miss*100:.1f}%)")
    for i, m in enumerate(means):
        ax.text(
            i,
            m + err_hi[i] + 2.0,
            f"{m:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.0, alpha=0.85),
        )
    ax.set_ylabel("Missed-unfamiliar rate (%) [with 95% bootstrap CI]")
    ax.set_title(title)
    ax.set_ylim(0, 108)
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _save_confused_grid(examples: List[dict], out_png: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not examples:
        return
    n = len(examples)
    cols = min(4, n)
    rows_n = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 3.2 * rows_n))
    axes_flat = np.array(axes).reshape(-1)
    fig.suptitle(title, fontsize=11)
    for ax in axes_flat:
        ax.axis("off")
    for i, ex in enumerate(examples):
        with Image.open(ex["abs_path"]) as im:
            boxed = letterbox_rgb(im, size=IMAGE_SIZE)
        axes_flat[i].imshow(boxed)
        axes_flat[i].set_title(
            f"true: {ex['label']} ({ex['source']})\npred: {ex['nearest_class']} (conf={ex['confidence']:.2f})\n{ex['decision']} (s={ex['score']:.3f})",
            fontsize=8,
        )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def _write_per_image_csv(records: List[dict], out_csv: Path) -> None:
    cols = ["path", "label", "pool", "source", "pred_idx", "nearest_class", "confidence", "score", "decision", "correct"]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, "") for k in cols})


def run_eval(dry_run: bool) -> int:
    if not dry_run and SEALED_JSON.exists():
        print(f"REFUSING TO RUN: {SEALED_JSON.as_posix()} already exists! Sealed evaluation may only run once.")
        return 2

    out_dir = (REPO_ROOT / "scratch" / "final_eval_dry_run") if dry_run else RESULTS_DIR
    if dry_run and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = load_manifest(DEFAULT_MANIFEST)
    train_rows = [r for r in manifest_rows if r["pool"] == "familiar" and r["split"] == "train"]
    val_rows = [r for r in manifest_rows if r["pool"] == "familiar" and r["split"] == "val"]

    if dry_run:
        fam_rows = list(val_rows)
        unf_rows = [r for r in manifest_rows if r["pool"] == "tune" and r["split"] == "tune"]
        unf_label = "Tune (DRY-RUN)"
        unf_classes = list(TUNE_CLASSES)
        # Never touch test or sealed in dry-run!
        assert all(r["pool"] != "sealed" and r["split"] != "test" for r in fam_rows + unf_rows)
        print(f"=== FINAL EVAL --dry-run (familiar val={len(fam_rows)}, tune={len(unf_rows)}; test & sealed UNTOUCHED) ===")
    else:
        fam_rows = [r for r in manifest_rows if r["pool"] == "familiar" and r["split"] == "test"]
        unf_rows = [r for r in manifest_rows if r["pool"] == "sealed" and r["split"] == "sealed"]
        unf_label = "Sealed"
        unf_classes = list(SEALED_CLASSES)
        print(f"=== SINGLE SEALED FINAL EVALUATION (familiar test={len(fam_rows)}, sealed={len(unf_rows)}) ===")

    # 1. Load frozen final model + decision.json
    final_model, cfg, class_means = _load_frozen_model_and_cfg(MODELS_DIR)
    score_type = str(cfg["score_type"])
    tau = float(cfg["tau"])
    temp = float(cfg["temperature"])
    extra_params = int(cfg.get("extra_params", 0))
    print(f"Loaded frozen model {cfg['run']} | score={score_type} | tau={tau:.5f} | T={temp:.4f}")

    # 2. Clean forward pass on final model (ONCE)
    fam_logits, fam_feats = _run_model_on_rows(final_model, fam_rows, condition="clean")
    unf_logits, unf_feats = _run_model_on_rows(final_model, unf_rows, condition="clean")

    fam_labels = np.array([CLASS_TO_IDX[r["label"]] for r in fam_rows], dtype=np.int64)
    fam_preds = np.argmax(fam_logits, axis=-1)
    unf_preds = np.argmax(unf_logits, axis=-1)
    fam_probs = softmax(fam_logits, temperature=temp, axis=-1)
    unf_probs = softmax(unf_logits, temperature=temp, axis=-1)

    fam_scores = compute_score(fam_logits, score_type, temperature=temp, features=fam_feats, class_means=class_means)
    unf_scores = compute_score(unf_logits, score_type, temperature=temp, features=unf_feats, class_means=class_means)
    fam_skip = decide_batch(fam_scores, tau)
    unf_skip = decide_batch(unf_scores, tau)

    # Metrics
    acc = float(accuracy_score(fam_labels, fam_preds))
    macro_f1 = float(f1_score(fam_labels, fam_preds, labels=list(range(len(FAMILIAR_CLASSES))), average="macro", zero_division=0))
    prec, rec, f1s, sup = precision_recall_fscore_support(
        fam_labels, fam_preds, labels=list(range(len(FAMILIAR_CLASSES))), average=None, zero_division=0
    )
    cm = confusion_matrix(fam_labels, fam_preds, labels=list(range(len(FAMILIAR_CLASSES))))
    unnecessary_record_rate = float(np.mean(~fam_skip))
    missed_unfamiliar_rate = float(np.mean(unf_skip))
    auroc = float(compute_auroc(fam_scores, unf_scores))
    fpr95 = float(compute_fpr_at_tpr(fam_scores, unf_scores, target_tpr=0.95))

    # Per-familiar-class unnecessary-record rate
    per_cls_rec_rate: Dict[str, float] = {}
    for idx, cls_name in enumerate(FAMILIAR_CLASSES):
        mask = fam_labels == idx
        per_cls_rec_rate[cls_name] = float(np.mean(~fam_skip[mask])) if np.any(mask) else float("nan")

    # Per-sealed/tune-class miss rate + bootstrap 95% CIs
    per_unf_cls: Dict[str, Dict[str, Any]] = {}
    for cls_name in unf_classes:
        idxs = [i for i, r in enumerate(unf_rows) if r["label"] == cls_name]
        if not idxs:
            continue
        ind = unf_skip[idxs].astype(np.float64)
        lo, hi = _bootstrap_ci(ind, n_boot=2000, seed=42)
        per_unf_cls[cls_name] = {
            "count": len(idxs),
            "missed": int(ind.sum()),
            "miss_rate": float(ind.mean()),
            "ci95_low": lo,
            "ci95_high": hi,
        }

    # Unfamiliar miss rate by source
    by_source: Dict[str, Dict[str, Any]] = {}
    for src in sorted({r["source"] for r in unf_rows}):
        idxs = [i for i, r in enumerate(unf_rows) if r["source"] == src]
        ind = unf_skip[idxs].astype(np.float64)
        lo, hi = _bootstrap_ci(ind, n_boot=2000, seed=42)
        by_source[src] = {
            "count": len(idxs),
            "missed": int(ind.sum()),
            "miss_rate": float(ind.mean()),
            "ci95_low": lo,
            "ci95_high": hi,
        }

    # Per-image records
    per_image: List[dict] = []
    for i, r in enumerate(fam_rows):
        p_idx = int(fam_preds[i])
        per_image.append(
            {
                "path": r["path"],
                "label": r["label"],
                "pool": r["pool"],
                "source": r["source"],
                "pred_idx": p_idx,
                "nearest_class": FAMILIAR_CLASSES[p_idx],
                "confidence": round(float(fam_probs[i, p_idx]), 6),
                "score": round(float(fam_scores[i]), 6) if np.isfinite(fam_scores[i]) else "",
                "decision": "skip" if fam_skip[i] else "record",
                "correct": int(p_idx == fam_labels[i]),
                "abs_path": str(REPO_ROOT / r["path"]),
                "tau": tau,
            }
        )
    for i, r in enumerate(unf_rows):
        p_idx = int(unf_preds[i])
        per_image.append(
            {
                "path": r["path"],
                "label": r["label"],
                "pool": r["pool"],
                "source": r["source"],
                "pred_idx": p_idx,
                "nearest_class": FAMILIAR_CLASSES[p_idx],
                "confidence": round(float(unf_probs[i, p_idx]), 6),
                "score": round(float(unf_scores[i]), 6) if np.isfinite(unf_scores[i]) else "",
                "decision": "skip" if unf_skip[i] else "record",
                "correct": int(not unf_skip[i]),
                "abs_path": str(REPO_ROOT / r["path"]),
                "tau": tau,
            }
        )

    _write_per_image_csv(per_image, out_dir / "per_image_scores.csv")

    # 3. Baseline A0 comparison on the EXACT same split
    print("Evaluating baseline A0_seed42 on the same split...")
    a0_model, a0_cfg, a0_means = _load_a0_baseline(train_rows, val_rows)
    a0_fam_logits, a0_fam_feats = _run_model_on_rows(a0_model, fam_rows, condition="clean")
    a0_unf_logits, a0_unf_feats = _run_model_on_rows(a0_model, unf_rows, condition="clean")
    a0_fam_preds = np.argmax(a0_fam_logits, axis=-1)
    a0_fam_scores = compute_score(a0_fam_logits, a0_cfg["score_type"], temperature=a0_cfg["temperature"], features=a0_fam_feats, class_means=a0_means)
    a0_unf_scores = compute_score(a0_unf_logits, a0_cfg["score_type"], temperature=a0_cfg["temperature"], features=a0_unf_feats, class_means=a0_means)
    a0_fam_skip = decide_batch(a0_fam_scores, a0_cfg["tau"])
    a0_unf_skip = decide_batch(a0_unf_scores, a0_cfg["tau"])
    a0_lim = check_model_limits(a0_model, file_path=REPO_ROOT / "models" / "runs" / "A0_seed42" / "best.pt", extra_params=a0_means.size if a0_cfg["score_type"] == "cosine" else 0)
    final_lim = check_model_limits(final_model, file_path=MODELS_DIR / "final.pt", extra_params=extra_params)

    a0_comparison = {
        "score_type": a0_cfg["score_type"],
        "tau": a0_cfg["tau"],
        "params": a0_lim["params"],
        "state_dict_mib": a0_lim["state_dict_mib"],
        "macs": a0_lim["macs"],
        "accuracy": float(accuracy_score(fam_labels, a0_fam_preds)),
        "macro_f1": float(f1_score(fam_labels, a0_fam_preds, labels=list(range(len(FAMILIAR_CLASSES))), average="macro", zero_division=0)),
        "unnecessary_record_rate": float(np.mean(~a0_fam_skip)),
        "missed_unfamiliar_rate": float(np.mean(a0_unf_skip)),
        "auroc": float(compute_auroc(a0_fam_scores, a0_unf_scores)),
        "fpr_at_95tpr": float(compute_fpr_at_tpr(a0_fam_scores, a0_unf_scores, target_tpr=0.95)),
    }

    # 4. Fixed-rule Grad-CAM mistakes (highest-scoring missed intruders & lowest-scoring unnecessary records)
    fam_rec_items = [x for x in per_image if x["pool"] == "familiar" and x["decision"] == "record" and x["score"] != ""]
    fam_rec_items.sort(key=lambda x: float(x["score"]))  # lowest-scoring unnecessary records
    unf_miss_items = [x for x in per_image if x["pool"] != "familiar" and x["decision"] == "skip" and x["score"] != ""]
    unf_miss_items.sort(key=lambda x: -float(x["score"]))  # highest-scoring missed intruders

    save_gradcam_panel(
        fam_rec_items[:4],
        final_model,
        out_dir / "gradcam_unnecessary_records.png",
        title="Lowest-Scoring Unnecessary Records (Familiar -> Record)",
    )
    save_gradcam_panel(
        unf_miss_items[:4],
        final_model,
        out_dir / "gradcam_missed_intruders.png",
        title=f"Highest-Scoring Missed Intruders ({unf_label} -> Skip)",
    )

    # Top confident familiar misclassifications (for Phase 6 Bonus #1)
    confused = [x for x in per_image if x["pool"] == "familiar" and x["correct"] == 0]
    confused.sort(key=lambda x: -float(x["confidence"]))
    _save_confused_grid(confused[:8], out_dir / "confused_images_grid.png", title="Most Confident Familiar Misclassifications")

    # 5. Core plots
    _plot_confusion_matrix(cm, out_dir / "confusion_matrix.png", title=f"{cfg['run']} Confusion Matrix (Familiar {'Val' if dry_run else 'Test'})")
    _plot_score_histogram(fam_scores, unf_scores, tau, score_type, unf_label, out_dir / "score_histogram.png")
    _plot_per_class_record_rate(per_cls_rec_rate, unnecessary_record_rate, out_dir / "per_class_record_rate.png", title=f"Unnecessary-Record Rate per Familiar Class ({'Val' if dry_run else 'Test'})")
    _plot_sealed_miss_ci(per_unf_cls, missed_unfamiliar_rate, out_dir / "unfamiliar_miss_rate_ci.png", title=f"Missed-Unfamiliar Rate per {unf_label} Class (95% Bootstrap CI)")

    # 6. Synthetic degradation sweep (PLAN.md section 9) — runs INSIDE the single sealed pass!
    print("Running synthetic degradation sweep (10 conditions)...")
    sweep: List[Dict[str, Any]] = []
    # For --dry-run, deterministically sample 250 familiar + 250 tune across classes for speed!
    if dry_run:
        rng_s = np.random.default_rng(42)
        s_fam_rows = [fam_rows[i] for i in sorted(rng_s.choice(len(fam_rows), size=min(250, len(fam_rows)), replace=False).tolist())]
        s_unf_rows = [unf_rows[i] for i in sorted(rng_s.choice(len(unf_rows), size=min(250, len(unf_rows)), replace=False).tolist())]
    else:
        s_fam_rows = fam_rows
        s_unf_rows = unf_rows
    s_fam_labels = np.array([CLASS_TO_IDX[r["label"]] for r in s_fam_rows], dtype=np.int64)
    for cond in DEGRADATION_NAMES:
        if cond == "clean" and not dry_run:
            fl, ff, ul, uf = fam_logits, fam_feats, unf_logits, unf_feats
        else:
            fl, ff = _run_model_on_rows(final_model, s_fam_rows, condition=cond, seed=42)
            ul, uf = _run_model_on_rows(final_model, s_unf_rows, condition=cond, seed=42)
        fp = np.argmax(fl, axis=-1)
        fs = compute_score(fl, score_type, temperature=temp, features=ff, class_means=class_means)
        us = compute_score(ul, score_type, temperature=temp, features=uf, class_means=class_means)
        f_skip = decide_batch(fs, tau)
        u_skip = decide_batch(us, tau)
        entry = {
            "condition": cond,
            "fam_accuracy": float(accuracy_score(s_fam_labels, fp)),
            "fam_macro_f1": float(f1_score(s_fam_labels, fp, labels=list(range(len(FAMILIAR_CLASSES))), average="macro", zero_division=0)),
            "unnecessary_record_rate": float(np.mean(~f_skip)),
            "missed_unfamiliar_rate": float(np.mean(u_skip)),
            "auroc": float(compute_auroc(fs, us)),
        }
        sweep.append(entry)
        print(
            f"  {cond:<18} | acc={entry['fam_accuracy']:.4f} f1={entry['fam_macro_f1']:.4f} "
            f"| unnec_rec={entry['unnecessary_record_rate']:.4f} missed_unf={entry['missed_unfamiliar_rate']:.4f} AUROC={entry['auroc']:.4f}"
        )

    def _strip_abs(items: List[dict]) -> List[dict]:
        return [{k: v for k, v in x.items() if k not in ("abs_path", "tau")} for x in items]

    report = {
        "dry_run": dry_run,
        "frozen_run": cfg["run"],
        "score_type": score_type,
        "temperature": temp,
        "tau": tau,
        "extra_params": extra_params,
        "familiar_split": "val" if dry_run else "test",
        "unfamiliar_pool": "tune" if dry_run else "sealed",
        "n_familiar": len(fam_rows),
        "n_unfamiliar": len(unf_rows),
        "final": {
            "params": final_lim["params"],
            "state_dict_mib": final_lim["state_dict_mib"],
            "onnx_bytes": int((MODELS_DIR / "final.onnx").stat().st_size),
            "pt_bytes": int((MODELS_DIR / "final.pt").stat().st_size),
            "macs": final_lim["macs"],
            "accuracy": acc,
            "macro_f1": macro_f1,
            "unnecessary_record_rate": unnecessary_record_rate,
            "missed_unfamiliar_rate": missed_unfamiliar_rate,
            "auroc": auroc,
            "fpr_at_95tpr": fpr95,
            "confusion_matrix": cm.tolist(),
            "per_class_metrics": {
                FAMILIAR_CLASSES[i]: {
                    "precision": float(prec[i]),
                    "recall": float(rec[i]),
                    "f1": float(f1s[i]),
                    "support": int(sup[i]),
                    "unnecessary_record_rate": per_cls_rec_rate[FAMILIAR_CLASSES[i]],
                }
                for i in range(len(FAMILIAR_CLASSES))
            },
            "per_unfamiliar_class": per_unf_cls,
            "unfamiliar_by_source": by_source,
        },
        "baseline_a0": a0_comparison,
        "mistakes": {
            "lowest_scoring_unnecessary_records": _strip_abs(fam_rec_items[:6]),
            "highest_scoring_missed_intruders": _strip_abs(unf_miss_items[:6]),
            "most_confident_confused_familiar": _strip_abs(confused[:8]),
            "gradcam_note": "Grad-CAM shows where the network looked, not proof of why it failed.",
        },
        "degradation_sweep": {
            "note": "Synthetic effects only, not real infrared footage.",
            "n_familiar": len(s_fam_rows),
            "n_unfamiliar": len(s_unf_rows),
            "conditions": sweep,
        },
        "cpu_name": get_cpu_name(),
    }

    out_json = out_dir / "sealed_eval.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {out_json.relative_to(REPO_ROOT).as_posix()} and all plots/CSVs.")
    print(
        f"  FINAL ({cfg['run']}): acc={acc:.4f} macro_f1={macro_f1:.4f} "
        f"| unnec_rec={unnecessary_record_rate:.4f} | missed_unf={missed_unfamiliar_rate:.4f} "
        f"| AUROC={auroc:.4f} | FPR@95TPR={fpr95:.4f}"
    )
    print(
        f"  A0_seed42          : acc={a0_comparison['accuracy']:.4f} macro_f1={a0_comparison['macro_f1']:.4f} "
        f"| unnec_rec={a0_comparison['unnecessary_record_rate']:.4f} | missed_unf={a0_comparison['missed_unfamiliar_rate']:.4f} "
        f"| AUROC={a0_comparison['auroc']:.4f} | FPR@95TPR={a0_comparison['fpr_at_95tpr']:.4f}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Single-shot sealed final evaluation.")
    parser.add_argument("--dry-run", action="store_true", help="Run on familiar val + tune only, writing to scratch/.")
    args = parser.parse_args(argv)
    return run_eval(dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
