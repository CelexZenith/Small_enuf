"""Reproducible PyTorch trainer with checkpointing, --fast-dev-run, and --overfit-test.

Supports both CPU (laptop) and CUDA GPU (Colab / Kaggle) with AMP on CUDA.
Never reads familiar/test or sealed images.

Examples:
    python -m src.train --overfit-test
    python -m src.train --config configs/a0_seed42.json --fast-dev-run
    python -m src.train --config configs/a0_seed42.json --export-provisional
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

from src.constants import FAMILIAR_CLASSES
from src.data import (
    DEFAULT_MANIFEST,
    ManifestDataset,
    compute_class_weights,
    ensure_aug_cache,
    ensure_eval_cache,
    ensure_night_val_cache,
    filter_rows,
    load_manifest,
    make_loader,
    subsample_per_class,
)
from src.evaluate import (
    append_run_row,
    classification_metrics,
    collect_outputs,
    evaluate_open_set,
    plot_training_curves,
)
from src.limits import MAX_WEIGHTS_BYTES, check_model_limits
from src.models import build_model
from src.preprocess import IMAGE_SIZE, build_train_transform

REPO_ROOT = Path(__file__).resolve().parent.parent


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_frac: float = 0.01) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_frac + (1.0 - min_lr_frac) * cosine)


def _logit_norm_loss(logits: torch.Tensor, targets: torch.Tensor, tau: float = 1.0, weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    norms = torch.norm(logits, p=2, dim=-1, keepdim=True).clamp(min=1e-7)
    scaled = (logits / norms) / tau
    return F.cross_entropy(scaled, targets, weight=weight)


def export_model_bundle(
    model: nn.Module,
    ckpt_path: Path,
    decision_info: Dict[str, Any],
    out_dir: Path = REPO_ROOT / "models",
    provisional: bool = False,
    run_name: str = "",
) -> Dict[str, Any]:
    """Save final.pt, export single-file final.onnx, check parity < 1e-4 & limits, write decision.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    final_pt = out_dir / "final.pt"
    final_onnx = out_dir / "final.onnx"
    decision_json = out_dir / "decision.json"

    model_cpu = model.cpu().eval()
    best_method = decision_info["best_method"]
    export_extra = best_method == "cosine"
    class_means_arr = None
    extra_params = 0
    state = dict(model_cpu.state_dict())
    if export_extra and decision_info.get("class_means") is not None:
        class_means_arr = np.asarray(decision_info["class_means"], dtype=np.float32)
        state["class_means"] = torch.from_numpy(class_means_arr)
        extra_params = int(class_means_arr.size)
    torch.save(state, final_pt)

    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    output_names = ["logits", "features"] if export_extra else ["logits"]

    class _ExportWrapper(nn.Module):
        def __init__(self, inner: nn.Module, return_feats: bool) -> None:
            super().__init__()
            self.inner = inner
            self.return_feats = return_feats

        def forward(self, x: torch.Tensor):
            feats = self.inner.forward_features(x)
            logits = self.inner.classifier(feats)
            if self.return_feats:
                return logits, feats
            return logits

    wrapper = _ExportWrapper(model_cpu, return_feats=export_extra).eval()
    # Export single-file ONNX (try legacy TorchScript exporter first to guarantee zero external data file).
    torch.onnx.export(
        wrapper,
        dummy,
        str(final_onnx),
        input_names=["input"],
        output_names=output_names,
        opset_version=18,
        dynamo=False,
    )

    # Parity check on fixed random inputs (< 1e-4).
    sess = ort.InferenceSession(str(final_onnx), providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    rng = np.random.default_rng(7)
    max_diff = 0.0
    for _ in range(5):
        x_np = rng.normal(0.0, 1.0, size=(1, 3, IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
        with torch.inference_mode():
            pt_out = wrapper(torch.from_numpy(x_np))
            pt_logits = (pt_out[0] if isinstance(pt_out, tuple) else pt_out).numpy()
        onnx_logits = sess.run(None, {inp_name: x_np})[0]
        max_diff = max(max_diff, float(np.max(np.abs(pt_logits - onnx_logits))))
    if max_diff >= 1e-4:
        raise RuntimeError(f"ONNX parity check failed: max_diff={max_diff:.6e} >= 1e-4")

    m_info = decision_info["methods"][best_method]
    decision_cfg: Dict[str, Any] = {
        "run": run_name,
        "provisional": bool(provisional),
        "classes": list(FAMILIAR_CLASSES),
        "image_size": IMAGE_SIZE,
        "score_type": best_method,
        "temperature": float(m_info["temperature"]),
        "tau": float(m_info["tau"]),
        "budget": float(decision_info["budget"]),
        "extra_params": extra_params,
        "nll_before": float(decision_info["nll_before"]),
        "nll_after": float(decision_info["nll_after"]),
        "ece_before": float(decision_info["ece_before"]),
        "ece_after": float(decision_info["ece_after"]),
        "onnx_parity_max_diff": float(max_diff),
        "onnx_bytes": int(final_onnx.stat().st_size),
        "pt_bytes": int(final_pt.stat().st_size),
    }
    if export_extra and class_means_arr is not None:
        decision_cfg["class_means"] = class_means_arr.tolist()
    decision_json.write_text(json.dumps(decision_cfg, indent=2), encoding="utf-8")

    lim_pt = check_model_limits(model_cpu, file_path=final_pt, extra_params=extra_params)
    lim_onnx = check_model_limits(model_cpu, file_path=final_onnx, extra_params=extra_params)
    if not (lim_pt["passed"] and lim_onnx["passed"]):
        raise RuntimeError(f"Saved model failed hard limits: pt={lim_pt}, onnx={lim_onnx}")
    if final_onnx.stat().st_size > MAX_WEIGHTS_BYTES:
        raise RuntimeError(f"ONNX file exceeds 5 MiB: {final_onnx.stat().st_size}")

    print(
        f"  [export] {final_pt.as_posix()} ({final_pt.stat().st_size / (1024*1024):.2f} MiB), "
        f"{final_onnx.as_posix()} ({final_onnx.stat().st_size / (1024*1024):.2f} MiB), "
        f"parity={max_diff:.2e}, score={best_method}, tau={m_info['tau']:.4f} (provisional={provisional})"
    )
    return decision_cfg


def run_overfit_test(args: argparse.Namespace) -> int:
    """Sanity check (PLAN.md section 6.1): overfit 64 train images to ~100% accuracy."""
    print("=== 64-image Overfit Sanity Check ===")
    seed_everything(42)
    device = resolve_device(args.device)
    out_dir = REPO_ROOT / "scratch" / "overfit_test"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_manifest(args.manifest)
    train_rows = filter_rows(rows, pool="familiar", split="train")
    subset = subsample_per_class(train_rows, max_per_class=8, seed=42)[:64]
    # Balance to 64 (7 per class = 63 + 1 extra)
    if len(subset) < 64:
        extras = [r for r in train_rows if r not in subset]
        subset.extend(extras[: 64 - len(subset)])
    path_map = ensure_eval_cache(subset)

    ds = ManifestDataset(subset, path_map=path_map, train_transform=None, has_familiar_labels=True)
    loader = make_loader(ds, batch_size=32, shuffle=True, seed=42)

    model = build_model("baseline_cnn", num_classes=len(FAMILIAR_CLASSES), pretrained=False, dropout=0.0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)

    best_acc = 0.0
    max_epochs = 80
    for ep in range(1, max_epochs + 1):
        model.train()
        correct = 0
        total = 0
        loss_sum = 0.0
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * x.size(0)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += x.size(0)
        acc = correct / total
        best_acc = max(best_acc, acc)
        if ep == 1 or ep % 10 == 0 or acc >= 1.0:
            print(f"  epoch {ep:02d}/{max_epochs}: loss={loss_sum/total:.4f} train_acc={acc:.4f}")
        if acc >= 1.0:
            break

    summary = {"images": len(subset), "best_train_acc": best_acc, "epochs": ep, "passed": best_acc >= 0.98}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Overfit test: {'PASS' if summary['passed'] else 'FAIL'} (best_train_acc={best_acc:.4f} in {ep} epochs)")
    return 0 if summary["passed"] else 1


def _write_history_csv(history: List[dict], path: Path) -> None:
    if not history:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def train_from_config(cfg: Dict[str, Any], args: argparse.Namespace) -> int:
    run_name = str(cfg["run"])
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"

    fast_dev = bool(args.fast_dev_run)
    if fast_dev:
        run_dir = REPO_ROOT / "scratch" / "fast_dev_run"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        epochs = 2
        patience = 2
        print(f"=== FAST DEV RUN ({run_name}, seed={seed}, 2 epochs, 32/class, writes ONLY to scratch/) ===")
    else:
        run_id = f"{run_name}_seed{seed}"
        run_dir = REPO_ROOT / "models" / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        epochs = int(args.epochs if args.epochs is not None else cfg.get("epochs", 60))
        patience = int(cfg.get("patience", 10))
        print(f"=== Training {run_id} on {device} (AMP={use_amp}) ===")

    batch_size = int(cfg.get("batch_size", 128))
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 0.01))
    model_name = str(cfg.get("model", "baseline_cnn"))
    pretrained = bool(cfg.get("pretrained", False))
    dropout = cfg.get("dropout")
    standard_aug = bool(cfg.get("standard_aug", False))
    night_aug = bool(cfg.get("night_aug", False))
    night_prob = float(cfg.get("night_prob", 0.4))
    scheduler_name = str(cfg.get("scheduler", "none")).lower()
    warmup_epochs = int(cfg.get("warmup_epochs", 3))
    use_oe = bool(cfg.get("outlier_exposure", False))
    oe_weight = float(cfg.get("oe_weight", 0.5))
    use_logit_norm = bool(cfg.get("logit_norm", False))
    logit_norm_tau = float(cfg.get("logit_norm_tau", 1.0))

    # Load ONLY allowed splits (never familiar/test, never sealed!).
    manifest_rows = load_manifest(args.manifest)
    train_rows = filter_rows(manifest_rows, pool="familiar", split="train")
    val_rows = filter_rows(manifest_rows, pool="familiar", split="val")
    tune_rows = [] if fast_dev else filter_rows(manifest_rows, pool="tune", split="tune")
    exp_rows = filter_rows(manifest_rows, pool="exposure", split="exposure") if use_oe else []

    if fast_dev:
        train_rows = subsample_per_class(train_rows, 32, seed=seed)
        val_rows = subsample_per_class(val_rows, 32, seed=seed)
        if use_oe:
            exp_rows = subsample_per_class(exp_rows, 32, seed=seed)

    # Prepare disk caches (never touches test or sealed).
    val_map = ensure_eval_cache(val_rows)
    night_val_map = ensure_night_val_cache(val_rows, seed=42)
    tune_map = ensure_eval_cache(tune_rows) if tune_rows else {}

    if standard_aug:
        train_map = ensure_aug_cache(train_rows)
        exp_map = ensure_aug_cache(exp_rows) if exp_rows else {}
        train_tf = build_train_transform(IMAGE_SIZE, standard_aug=True, night_aug=night_aug, night_prob=night_prob, seed=seed)
    else:
        train_map = ensure_eval_cache(train_rows)
        exp_map = ensure_eval_cache(exp_rows) if exp_rows else {}
        train_tf = build_train_transform(IMAGE_SIZE, standard_aug=False, night_aug=night_aug, night_prob=night_prob, seed=seed) if night_aug else None

    train_ds = ManifestDataset(train_rows, path_map=train_map, train_transform=train_tf, has_familiar_labels=True)
    train_eval_map = ensure_eval_cache(train_rows)
    train_eval_ds = ManifestDataset(train_rows, path_map=train_eval_map, train_transform=None, has_familiar_labels=True)
    val_ds = ManifestDataset(val_rows, path_map=val_map, train_transform=None, has_familiar_labels=True)
    night_val_ds = ManifestDataset(val_rows, path_map=night_val_map, train_transform=None, has_familiar_labels=True)
    tune_ds = ManifestDataset(tune_rows, path_map=tune_map, train_transform=None, has_familiar_labels=False) if tune_rows else None
    exp_ds = ManifestDataset(exp_rows, path_map=exp_map, train_transform=train_tf, has_familiar_labels=False) if exp_rows else None

    train_loader = make_loader(train_ds, batch_size=batch_size, shuffle=True, seed=seed)
    train_eval_loader = make_loader(train_eval_ds, batch_size=batch_size, shuffle=False, seed=seed)
    val_loader = make_loader(val_ds, batch_size=batch_size, shuffle=False, seed=seed)
    night_val_loader = make_loader(night_val_ds, batch_size=batch_size, shuffle=False, seed=seed)
    tune_loader = make_loader(tune_ds, batch_size=batch_size, shuffle=False, seed=seed) if tune_ds else None
    exp_loader = make_loader(exp_ds, batch_size=batch_size, shuffle=True, seed=seed + 100) if exp_ds else None

    # Class weights only if max/min ratio > 2.0 (PLAN.md section 6.1).
    cw_mode = str(cfg.get("use_class_weights", "auto"))
    if cw_mode == "auto" and not fast_dev:
        class_weights, cw_info = compute_class_weights(train_rows, num_classes=len(FAMILIAR_CLASSES), ratio_threshold=2.0)
    elif cw_mode == "always":
        class_weights, cw_info = compute_class_weights(train_rows, num_classes=len(FAMILIAR_CLASSES), ratio_threshold=0.0)
    else:
        class_weights, cw_info = None, {"applied": False}
    print(f"  class_weights: {cw_info}")
    weight_tensor = class_weights.to(device) if class_weights is not None else None

    model = build_model(model_name, num_classes=len(FAMILIAR_CLASSES), pretrained=pretrained, dropout=dropout).to(device)

    # Pretrained two-stage recipe (PLAN.md section 6.1).
    head_only_epochs = int(cfg.get("head_only_epochs", 3 if pretrained else 0))
    backbone_lr = float(cfg.get("backbone_lr", 1e-4 if pretrained else lr))

    if pretrained and hasattr(model, "features"):
        head_params = list(model.classifier.parameters())
        backbone_params = list(model.features.parameters())
        optimizer = torch.optim.AdamW(
            [{"params": backbone_params, "lr": backbone_lr}, {"params": head_params, "lr": lr}],
            weight_decay=weight_decay,
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_f1 = -1.0
    best_epoch = 0
    bad_epochs = 0
    history: List[dict] = []
    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"

    if args.resume and last_ckpt.exists():
        ckpt = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_epoch = int(ckpt["best_epoch"])
        bad_epochs = int(ckpt["bad_epochs"])
        history = list(ckpt["history"])
        print(f"  [resume] continuing from epoch {start_epoch} (best_val_f1={best_val_f1:.4f} at ep {best_epoch})")

    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = warmup_epochs * steps_per_epoch
    global_step = (start_epoch - 1) * steps_per_epoch

    exp_iter = iter(exp_loader) if exp_loader is not None else None
    t_train_start = time.perf_counter()

    for epoch in range(start_epoch, epochs + 1):
        t_ep = time.perf_counter()
        in_head_only = pretrained and epoch <= head_only_epochs and hasattr(model, "features")

        if pretrained and epoch == head_only_epochs + 1 and hasattr(model, "features"):
            # Don't let head-only warm-up epochs consume full fine-tuning early-stop patience.
            bad_epochs = 0

        if in_head_only:
            model.features.eval()
            model.classifier.train()
            for p in model.features.parameters():
                p.requires_grad = False
        else:
            model.train()
            for p in model.parameters():
                p.requires_grad = True

        tr_loss_sum = 0.0
        tr_total = 0
        tr_preds: List[np.ndarray] = []
        tr_labels: List[np.ndarray] = []

        for x, y, _ in train_loader:
            if in_head_only:
                optimizer.param_groups[0]["lr"] = 0.0
                optimizer.param_groups[1]["lr"] = lr
            elif scheduler_name == "cosine":
                if pretrained and hasattr(model, "features"):
                    ft_step = max(0, global_step - head_only_epochs * steps_per_epoch)
                    ft_total = max(1, (epochs - head_only_epochs) * steps_per_epoch)
                    optimizer.param_groups[0]["lr"] = _cosine_lr(ft_step, ft_total, warmup_steps, backbone_lr)
                    optimizer.param_groups[1]["lr"] = _cosine_lr(ft_step, ft_total, warmup_steps, lr)
                else:
                    optimizer.param_groups[0]["lr"] = _cosine_lr(global_step, total_steps, warmup_steps, lr)
            elif pretrained and hasattr(model, "features"):
                # Explicitly restore backbone_lr after head-only epochs!
                optimizer.param_groups[0]["lr"] = backbone_lr
                optimizer.param_groups[1]["lr"] = lr

            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                if use_logit_norm:
                    loss = _logit_norm_loss(logits, y, tau=logit_norm_tau, weight=weight_tensor)
                else:
                    loss = F.cross_entropy(logits, y, weight=weight_tensor)

                if use_oe and exp_iter is not None:
                    try:
                        ex, _, _ = next(exp_iter)
                    except StopIteration:
                        exp_iter = iter(exp_loader)  # type: ignore[arg-type]
                        ex, _, _ = next(exp_iter)
                    ex = ex.to(device, non_blocking=True)
                    e_logits = model(ex)
                    oe_loss = torch.mean(-torch.mean(F.log_softmax(e_logits, dim=1), dim=1))
                    loss = loss + oe_weight * oe_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = x.size(0)
            tr_loss_sum += float(loss.item()) * bs
            tr_total += bs
            tr_preds.append(logits.detach().argmax(dim=1).cpu().numpy())
            tr_labels.append(y.detach().cpu().numpy())
            global_step += 1

        tr_preds_arr = np.concatenate(tr_preds)
        tr_labels_arr = np.concatenate(tr_labels)
        tr_acc = float(accuracy_score(tr_labels_arr, tr_preds_arr))
        tr_f1 = float(f1_score(tr_labels_arr, tr_preds_arr, average="macro", zero_division=0))

        # Evaluate on clean val and fixed night-val.
        val_out = collect_outputs(model, val_loader, device, use_amp=use_amp)
        val_m = classification_metrics(val_out["logits"], val_out["labels"])
        night_out = collect_outputs(model, night_val_loader, device, use_amp=use_amp)
        night_m = classification_metrics(night_out["logits"], night_out["labels"])

        ep_sec = time.perf_counter() - t_ep
        row = {
            "epoch": epoch,
            "train_loss": round(tr_loss_sum / max(1, tr_total), 5),
            "train_acc": round(tr_acc, 5),
            "train_macro_f1": round(tr_f1, 5),
            "val_loss": round(val_m["loss"], 5),
            "val_acc": round(val_m["accuracy"], 5),
            "val_macro_f1": round(val_m["macro_f1"], 5),
            "night_val_loss": round(night_m["loss"], 5),
            "night_val_acc": round(night_m["accuracy"], 5),
            "night_val_macro_f1": round(night_m["macro_f1"], 5),
            "lr": round(float(optimizer.param_groups[-1]["lr"]), 7),
            "epoch_sec": round(ep_sec, 2),
        }
        history.append(row)

        improved = val_m["macro_f1"] > best_val_f1
        if improved:
            best_val_f1 = val_m["macro_f1"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), best_ckpt)
        else:
            bad_epochs += 1

        # Save resumable checkpoint every epoch.
        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict(),
                "best_val_f1": best_val_f1,
                "best_epoch": best_epoch,
                "bad_epochs": bad_epochs,
                "history": history,
            },
            last_ckpt,
        )
        _write_history_csv(history, run_dir / "history.csv")

        star = " *" if improved else ""
        print(
            f"  ep {epoch:02d}/{epochs} ({ep_sec:4.1f}s) | "
            f"tr loss={row['train_loss']:.4f} f1={row['train_macro_f1']:.4f} | "
            f"val acc={row['val_acc']:.4f} f1={row['val_macro_f1']:.4f} | "
            f"night f1={row['night_val_macro_f1']:.4f}{star}"
        )

        if not in_head_only and bad_epochs >= patience:
            print(f"  [early-stop] no val macro F1 improvement for {patience} epochs (best={best_val_f1:.4f} at ep {best_epoch})")
            break

    total_sec = time.perf_counter() - t_train_start
    print(f"  Training done in {total_sec:.1f}s. Best val macro F1={best_val_f1:.4f} at epoch {best_epoch}.")

    # Load best checkpoint for validation, tune open-set evaluation, and limits check.
    model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=True))
    val_out = collect_outputs(model, val_loader, device, use_amp=use_amp)
    val_m = classification_metrics(val_out["logits"], val_out["labels"])
    night_out = collect_outputs(model, night_val_loader, device, use_amp=use_amp)
    night_m = classification_metrics(night_out["logits"], night_out["labels"])

    if fast_dev:
        plot_training_curves(history, run_dir / "curves.png", title=f"Fast Dev Run: {run_name}")
        summary = {
            "run": run_name,
            "fast_dev_run": True,
            "epochs_ran": len(history),
            "best_val_macro_f1": val_m["macro_f1"],
            "train_sec": round(total_sec, 2),
        }
        (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  [fast-dev-run] OK — wrote only to {run_dir.relative_to(REPO_ROOT).as_posix()}")
        return 0

    # Collect train features (for cosine prototype evaluation) and tune outputs.
    train_eval_out = collect_outputs(model, train_eval_loader, device, use_amp=use_amp)
    tune_out = collect_outputs(model, tune_loader, device, use_amp=use_amp)
    open_set = evaluate_open_set(
        val_out,
        tune_out,
        train_features=train_eval_out["features"],
        train_labels=train_eval_out["labels"],
        num_classes=len(FAMILIAR_CLASSES),
        budget=0.10,
    )
    best_method = open_set["best_method"]
    bm = open_set["methods"][best_method]

    # Measure hard limits + 1-thread CPU latency.
    lim = check_model_limits(model.cpu(), file_path=best_ckpt, run_benchmark=True, warmup=20, runs=200)
    if not lim["passed"]:
        print(f"  WARNING: model failed hard limits: {lim['checks']}")

    # Save results artifacts (never raw images).
    results_dir = REPO_ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{run_name.lower()}_seed{seed}"
    _write_history_csv(history, results_dir / f"{run_id}_history.csv")
    plot_training_curves(
        history,
        results_dir / f"{run_id}_curves.png",
        title=f"{run_name} (seed={seed}) — best val macro F1={val_m['macro_f1']:.4f} @ ep {best_epoch}",
    )

    # Don't bloat summary JSON with full 9x576 class means array.
    open_set_summary = {k: v for k, v in open_set.items() if k != "class_means"}
    summary = {
        "run": run_name,
        "parent": cfg.get("parent", "none"),
        "change": cfg.get("change", ""),
        "seed": seed,
        "config": cfg,
        "class_weights": cw_info,
        "epochs_ran": len(history),
        "best_epoch": best_epoch,
        "train_sec": round(total_sec, 2),
        "device": str(device),
        "val": val_m,
        "night_val": {"loss": night_m["loss"], "accuracy": night_m["accuracy"], "macro_f1": night_m["macro_f1"]},
        "open_set_val_vs_tune": open_set_summary,
        "limits": lim,
    }
    (results_dir / f"{run_id}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    rel_cfg = Path(args.config).resolve().relative_to(REPO_ROOT).as_posix() if args.config else ""
    append_run_row(
        results_dir / "runs.csv",
        {
            "run": run_name,
            "parent": cfg.get("parent", "none"),
            "change": cfg.get("change", ""),
            "seed": seed,
            "params": lim["params"],
            "MiB": round(lim["state_dict_mib"], 3),
            "MACs": lim["macs"],
            "CPU_ms": round(lim["cpu"]["mean_ms"], 3),
            "val_accuracy": round(val_m["accuracy"], 4),
            "val_macro_f1": round(val_m["macro_f1"], 4),
            "night_val_macro_f1": round(night_m["macro_f1"], 4),
            "tune_auroc": round(bm["auroc"], 4),
            "tune_miss_rate": round(bm["miss_rate"], 4),
            "score_type": best_method,
            "tau": round(bm["tau"], 5),
            "best_epoch": best_epoch,
            "epochs_ran": len(history),
            "config_path": rel_cfg,
        },
    )

    print(
        f"  [results] val_acc={val_m['accuracy']:.4f} val_f1={val_m['macro_f1']:.4f} "
        f"night_f1={night_m['macro_f1']:.4f} | best score={best_method} "
        f"tune_AUROC={bm['auroc']:.4f} tune_miss@10%={bm['miss_rate']:.4f}"
    )

    if args.export_provisional:
        export_model_bundle(
            model,
            ckpt_path=best_ckpt,
            decision_info=open_set,
            out_dir=REPO_ROOT / "models",
            provisional=True,
            run_name=f"{run_name}_seed{seed}",
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a Small enough model from a JSON config.")
    parser.add_argument("--config", type=Path, default=None, help="Path to run JSON config.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--fast-dev-run", action="store_true", help="2 epochs, 32/class, writes only to scratch/.")
    parser.add_argument("--overfit-test", action="store_true", help="Overfit 64 train images to verify pipeline.")
    parser.add_argument("--resume", action="store_true", help="Resume from models/runs/<run>/last.pt.")
    parser.add_argument("--export-provisional", action="store_true", help="Export best.pt -> models/final.{pt,onnx} + decision.json.")
    args = parser.parse_args(argv)

    if args.overfit_test:
        return run_overfit_test(args)
    if args.config is None:
        parser.error("--config is required unless --overfit-test is specified.")
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    return train_from_config(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
