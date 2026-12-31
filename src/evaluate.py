"""Evaluation metrics, open-set score comparison, curve plotting, and runs.csv logging."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader

from src.constants import FAMILIAR_CLASSES
from src.decision import (
    compute_auroc,
    compute_class_means,
    compute_fpr_at_tpr,
    compute_per_class_thresholds,
    compute_score,
    compute_threshold,
    decide_batch,
    expected_calibration_error,
    fit_temperature,
    nll_loss,
)

RUNS_CSV_COLUMNS: List[str] = [
    "run",
    "parent",
    "change",
    "seed",
    "params",
    "MiB",
    "MACs",
    "CPU_ms",
    "val_accuracy",
    "val_macro_f1",
    "night_val_macro_f1",
    "tune_auroc",
    "tune_miss_rate",
    "score_type",
    "tau",
    "best_epoch",
    "epochs_ran",
    "config_path",
]


@torch.inference_mode()
def collect_outputs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool = False,
) -> Dict[str, Any]:
    """Run forward pass and return logits, penultimate features, labels, and relative paths."""
    was_training = model.training
    model.eval()
    all_logits: List[np.ndarray] = []
    all_feats: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_paths: List[str] = []

    try:
        for x, y, paths in loader:
            x = x.to(device, non_blocking=True)
            if use_amp and device.type == "cuda":
                with torch.amp.autocast("cuda"):
                    feats = model.forward_features(x)
                    logits = model.classifier(feats)
            else:
                feats = model.forward_features(x)
                logits = model.classifier(feats)
            all_logits.append(logits.float().cpu().numpy())
            all_feats.append(feats.float().cpu().numpy())
            all_labels.append(y.numpy())
            all_paths.extend(list(paths))
    finally:
        model.train(was_training)

    return {
        "logits": np.concatenate(all_logits, axis=0) if all_logits else np.empty((0, len(FAMILIAR_CLASSES))),
        "features": np.concatenate(all_feats, axis=0) if all_feats else np.empty((0, 0)),
        "labels": np.concatenate(all_labels, axis=0) if all_labels else np.empty((0,), dtype=np.int64),
        "paths": all_paths,
    }


def classification_metrics(
    logits: np.ndarray,
    labels: np.ndarray,
    num_classes: int = len(FAMILIAR_CLASSES),
) -> Dict[str, Any]:
    """Compute cross-entropy loss, accuracy, macro F1, per-class P/R/F1, and confusion matrix."""
    preds = np.argmax(logits, axis=-1)
    with torch.no_grad():
        loss = float(F.cross_entropy(torch.from_numpy(logits).float(), torch.from_numpy(labels).long()).item())
    acc = float(accuracy_score(labels, preds))
    macro_f1 = float(f1_score(labels, preds, labels=list(range(num_classes)), average="macro", zero_division=0))
    prec, rec, f1s, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), average=None, zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))
    return {
        "loss": loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": {
            FAMILIAR_CLASSES[i]: {
                "precision": float(prec[i]),
                "recall": float(rec[i]),
                "f1": float(f1s[i]),
                "support": int(support[i]),
            }
            for i in range(num_classes)
        },
        "confusion_matrix": cm.tolist(),
    }


def evaluate_open_set(
    val_out: Dict[str, Any],
    unf_out: Dict[str, Any],
    train_features: np.ndarray | None = None,
    train_labels: np.ndarray | None = None,
    num_classes: int = len(FAMILIAR_CLASSES),
    budget: float = 0.10,
) -> Dict[str, Any]:
    """Compare familiarity score types on familiar-val vs unfamiliar pool (tune in Phases 2-4)."""
    val_logits = val_out["logits"]
    val_labels = val_out["labels"]
    unf_logits = unf_out["logits"]

    temp = fit_temperature(val_logits, val_labels)
    nll_before = nll_loss(val_logits, val_labels, temperature=1.0)
    nll_after = nll_loss(val_logits, val_labels, temperature=temp)
    ece_before = expected_calibration_error(val_logits, val_labels, temperature=1.0)
    ece_after = expected_calibration_error(val_logits, val_labels, temperature=temp)

    class_means = None
    if train_features is not None and train_labels is not None and train_features.size > 0:
        class_means = compute_class_means(train_features, train_labels, num_classes=num_classes)

    methods = ["msp", "temp_msp", "max_logit", "energy"]
    if class_means is not None:
        methods.append("cosine")

    results: Dict[str, Dict[str, float]] = {}
    for method in methods:
        t_use = temp if method == "temp_msp" else 1.0
        val_scores = compute_score(
            val_logits,
            method=method,
            temperature=t_use,
            features=val_out["features"],
            class_means=class_means,
        )
        unf_scores = compute_score(
            unf_logits,
            method=method,
            temperature=t_use,
            features=unf_out["features"],
            class_means=class_means,
        )
        auroc = compute_auroc(val_scores, unf_scores)
        tau = compute_threshold(val_scores, budget=budget)
        fam_record_rate = float(np.mean(~decide_batch(val_scores, tau)))
        unf_miss_rate = float(np.mean(decide_batch(unf_scores, tau)))
        fpr95 = compute_fpr_at_tpr(val_scores, unf_scores, target_tpr=0.95)

        val_preds = np.argmax(val_logits, axis=-1)
        unf_preds = np.argmax(unf_logits, axis=-1)
        taus_pc = compute_per_class_thresholds(val_scores, val_preds, num_classes=num_classes, budget=budget)
        pc_unf_skip = np.array(
            [bool(np.isfinite(s) and s >= taus_pc[p]) for s, p in zip(unf_scores, unf_preds)], dtype=bool
        )
        pc_miss_rate = float(np.mean(pc_unf_skip))

        results[method] = {
            "temperature": float(t_use),
            "auroc": float(auroc),
            "tau": float(tau),
            "val_record_rate": fam_record_rate,
            "miss_rate": unf_miss_rate,
            "per_class_tau_miss_rate": pc_miss_rate,
            "fpr_at_95tpr": float(fpr95),
        }

    # Select best score type by AUROC on val vs tune (PLAN.md section 7 step 2).
    best_method = max(results.keys(), key=lambda m: results[m]["auroc"])
    return {
        "temperature": float(temp),
        "nll_before": float(nll_before),
        "nll_after": float(nll_after),
        "ece_before": float(ece_before),
        "ece_after": float(ece_after),
        "budget": float(budget),
        "best_method": best_method,
        "methods": results,
        "class_means": None if class_means is None else class_means.tolist(),
    }


def plot_training_curves(
    history: Sequence[dict],
    out_png: str | Path,
    title: str = "Training Curves",
) -> Path:
    """Save loss, accuracy, and macro F1 training/validation curves."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [int(h["epoch"]) for h in history]
    out_path = Path(out_png)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    fig.suptitle(title, fontsize=12)

    # Loss
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="Train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="Val (clean)")
    if "night_val_loss" in history[0]:
        axes[0].plot(epochs, [h["night_val_loss"] for h in history], label="Val (night)", linestyle="--")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Accuracy
    axes[1].plot(epochs, [h["train_acc"] for h in history], label="Train")
    axes[1].plot(epochs, [h["val_acc"] for h in history], label="Val (clean)")
    if "night_val_acc" in history[0]:
        axes[1].plot(epochs, [h["night_val_acc"] for h in history], label="Val (night)", linestyle="--")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    # Macro F1
    axes[2].plot(epochs, [h["train_macro_f1"] for h in history], label="Train")
    axes[2].plot(epochs, [h["val_macro_f1"] for h in history], label="Val (clean)")
    if "night_val_macro_f1" in history[0]:
        axes[2].plot(epochs, [h["night_val_macro_f1"] for h in history], label="Val (night)", linestyle="--")
    axes[2].set_title("Macro F1")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylim(0, 1.02)
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def append_run_row(runs_csv: str | Path, row: Dict[str, Any]) -> None:
    """Append or replace a (run, seed) row in results/runs.csv."""
    p = Path(runs_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing: List[Dict[str, str]] = []
    if p.exists():
        with p.open("r", encoding="utf-8", newline="") as f:
            existing = list(csv.DictReader(f))

    key = (str(row["run"]), str(row["seed"]))
    existing = [r for r in existing if (str(r.get("run", "")), str(r.get("seed", ""))) != key]
    formatted = {col: row.get(col, "") for col in RUNS_CSV_COLUMNS}
    existing.append({k: str(v) for k, v in formatted.items()})

    with p.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RUNS_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(existing)
