"""Phase 6 bonus analyses (PLAN.md section 9, items 1-3).

IMPORTANT: Never runs any model on sealed or familiar test images!
  - Item 1 (confused images): grid already saved by final_eval.py; notes in results/confused_images_notes.md
  - Item 2 (night stress test plot): reads saved numbers from results/sealed_eval.json ONLY
  - Item 3 (FP16 size reduction): measures size & metric change on familiar VAL + TUNE only
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.constants import FAMILIAR_CLASSES
from src.data import DEFAULT_MANIFEST, ManifestDataset, ensure_eval_cache, filter_rows, load_manifest, make_loader
from src.decision import compute_auroc, compute_score, decide_batch
from src.evaluate import collect_outputs
from src.limits import measure_state_dict_bytes
from src.models import build_model

RESULTS_DIR = REPO_ROOT / "results"
MODELS_DIR = REPO_ROOT / "models"


def plot_night_stress_test() -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = json.loads((RESULTS_DIR / "sealed_eval.json").read_text(encoding="utf-8"))
    conds = data["degradation_sweep"]["conditions"]
    by_name = {c["condition"]: c for c in conds}

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))
    fig.suptitle(
        "Synthetic Night & Blur Stress Test (C1_seed44 on Familiar Test + Sealed — synthetic effects, not real IR footage)",
        fontsize=11,
    )

    # Panel 1: Brightness + Poisson-Gaussian noise
    bright_keys = ["clean", "bright_1.0_noise", "bright_0.5_noise", "bright_0.25_noise", "bright_0.1_noise", "bright_0.05_noise"]
    bright_labels = ["clean", "1.0\n+noise", "0.5\n+noise", "0.25\n+noise", "0.1\n+noise", "0.05\n+noise"]
    x = np.arange(len(bright_keys))
    axes[0].plot(x, [by_name[k]["fam_accuracy"] * 100 for k in bright_keys], marker="o", label="Fam. accuracy")
    axes[0].plot(x, [by_name[k]["unnecessary_record_rate"] * 100 for k in bright_keys], marker="s", label="Unnec. record")
    axes[0].plot(x, [by_name[k]["missed_unfamiliar_rate"] * 100 for k in bright_keys], marker="^", label="Missed unfamiliar")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(bright_labels, fontsize=8)
    axes[0].set_ylim(-2, 105)
    axes[0].set_ylabel("Rate (%)")
    axes[0].set_title("Dimming + Poisson-Gaussian Noise")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    # Panel 2: Motion blur kernel sizes 3, 7, 11
    blur_keys = ["clean", "motion_blur_3", "motion_blur_7", "motion_blur_11"]
    blur_labels = ["clean", "k=3", "k=7", "k=11"]
    xb = np.arange(len(blur_keys))
    axes[1].plot(xb, [by_name[k]["fam_accuracy"] * 100 for k in blur_keys], marker="o", label="Fam. accuracy")
    axes[1].plot(xb, [by_name[k]["unnecessary_record_rate"] * 100 for k in blur_keys], marker="s", label="Unnec. record")
    axes[1].plot(xb, [by_name[k]["missed_unfamiliar_rate"] * 100 for k in blur_keys], marker="^", label="Missed unfamiliar")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(blur_labels, fontsize=9)
    axes[1].set_ylim(-2, 105)
    axes[1].set_title("Motion Blur")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    # Panel 3: Clean vs IR vignette summary bars
    ir_keys = ["clean", "ir_vignette"]
    w = 0.25
    xi = np.arange(len(ir_keys))
    axes[2].bar(xi - w, [by_name[k]["fam_accuracy"] * 100 for k in ir_keys], width=w, label="Fam. accuracy")
    axes[2].bar(xi, [by_name[k]["unnecessary_record_rate"] * 100 for k in ir_keys], width=w, label="Unnec. record")
    axes[2].bar(xi + w, [by_name[k]["missed_unfamiliar_rate"] * 100 for k in ir_keys], width=w, label="Missed unfamiliar")
    axes[2].set_xticks(xi)
    axes[2].set_xticklabels(["clean", "IR grey\n+ vignette"], fontsize=9)
    axes[2].set_ylim(0, 105)
    axes[2].set_title("Synthetic IR + Radial Vignette")
    axes[2].grid(True, axis="y", alpha=0.3)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    out_png = RESULTS_DIR / "night_stress_test.png"
    fig.savefig(out_png, dpi=150)
    plt.close(fig)

    # Check fail-safe monotonicity: dimming and blur should record more and miss fewer!
    dim_rec = [by_name[k]["unnecessary_record_rate"] for k in bright_keys]
    dim_miss = [by_name[k]["missed_unfamiliar_rate"] for k in bright_keys]
    blur_rec = [by_name[k]["unnecessary_record_rate"] for k in blur_keys]
    blur_miss = [by_name[k]["missed_unfamiliar_rate"] for k in blur_keys]
    ir_safe = by_name["ir_vignette"]["unnecessary_record_rate"] > by_name["clean"]["unnecessary_record_rate"] and (
        by_name["ir_vignette"]["missed_unfamiliar_rate"] < by_name["clean"]["missed_unfamiliar_rate"]
    )
    summary = {
        "dimming_record_monotonic_up": all(dim_rec[i] <= dim_rec[i + 1] for i in range(len(dim_rec) - 1)),
        "dimming_miss_monotonic_down": all(dim_miss[i] >= dim_miss[i + 1] for i in range(len(dim_miss) - 1)),
        "blur_record_monotonic_up": all(blur_rec[i] <= blur_rec[i + 1] for i in range(len(blur_rec) - 1)),
        "blur_miss_monotonic_down": all(blur_miss[i] >= blur_miss[i + 1] for i in range(len(blur_miss) - 1)),
        "ir_vignette_fails_safe": bool(ir_safe),
        "pitch_dark_0.05_unnec_rec": by_name["bright_0.05_noise"]["unnecessary_record_rate"],
        "pitch_dark_0.05_missed_unf": by_name["bright_0.05_noise"]["missed_unfamiliar_rate"],
    }
    print("Night stress test fail-safe check:", json.dumps(summary, indent=2))
    return summary


def evaluate_fp16_on_val_and_tune() -> dict:
    """Measure FP16 serialization size and metric delta on familiar val + tune (never sealed!)."""
    cfg = json.loads((MODELS_DIR / "decision.json").read_text(encoding="utf-8"))
    state_fp32 = torch.load(MODELS_DIR / "final.pt", map_location="cpu", weights_only=True)
    class_means = state_fp32.pop("class_means").cpu().numpy().astype(np.float32)

    m_fp32 = build_model("mobilenet_v3_small_slim", num_classes=len(FAMILIAR_CLASSES), pretrained=False)
    m_fp32.load_state_dict(state_fp32)
    m_fp32.eval()

    # Quantize weights to FP16, then cast back to FP32 for CPU inference (simulates FP16 storage round-trip).
    state_fp16 = {k: (v.to(torch.float16) if v.is_floating_point() else v) for k, v in state_fp32.items()}
    cm_fp16 = class_means.astype(np.float16).astype(np.float32)
    fp16_state_with_cm = dict(state_fp16)
    fp16_state_with_cm["class_means"] = torch.from_numpy(class_means.astype(np.float16))
    fp16_out = REPO_ROOT / "models" / "runs" / "C1_seed44" / "final_fp16.pt"
    fp16_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(fp16_state_with_cm, fp16_out)

    # Size comparison (uncompressed ZIP_STORED and legacy pickle)
    sizes_32 = measure_state_dict_bytes(m_fp32, dtype=torch.float32)
    sizes_16 = measure_state_dict_bytes(m_fp32, dtype=torch.float16)
    fp32_file_bytes = int((MODELS_DIR / "final.pt").stat().st_size)
    fp16_file_bytes = int(fp16_out.stat().st_size)

    m_fp16_rt = build_model("mobilenet_v3_small_slim", num_classes=len(FAMILIAR_CLASSES), pretrained=False)
    m_fp16_rt.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state_fp16.items()})
    m_fp16_rt.eval()

    manifest = load_manifest(DEFAULT_MANIFEST)
    val_rows = filter_rows(manifest, "familiar", "val")
    tune_rows = filter_rows(manifest, "tune", "tune")
    path_map = ensure_eval_cache(val_rows + tune_rows)
    val_loader = make_loader(ManifestDataset(val_rows, path_map=path_map, has_familiar_labels=True), batch_size=128)
    tune_loader = make_loader(ManifestDataset(tune_rows, path_map=path_map, has_familiar_labels=False), batch_size=128)

    tau = float(cfg["tau"])
    score_type = str(cfg["score_type"])
    temp = float(cfg["temperature"])

    def _metrics(model: torch.nn.Module, cm: np.ndarray) -> dict:
        vo = collect_outputs(model, val_loader, torch.device("cpu"))
        to = collect_outputs(model, tune_loader, torch.device("cpu"))
        vp = np.argmax(vo["logits"], axis=-1)
        vs = compute_score(vo["logits"], score_type, temperature=temp, features=vo["features"], class_means=cm)
        ts = compute_score(to["logits"], score_type, temperature=temp, features=to["features"], class_means=cm)
        return {
            "val_accuracy": float(accuracy_score(vo["labels"], vp)),
            "val_macro_f1": float(f1_score(vo["labels"], vp, labels=list(range(len(FAMILIAR_CLASSES))), average="macro", zero_division=0)),
            "val_unnecessary_record_rate": float(np.mean(~decide_batch(vs, tau))),
            "tune_missed_unfamiliar_rate": float(np.mean(decide_batch(ts, tau))),
            "tune_auroc": float(compute_auroc(vs, ts)),
        }

    met_32 = _metrics(m_fp32, class_means)
    met_16 = _metrics(m_fp16_rt, cm_fp16)

    out = {
        "note": "Evaluated on familiar val + tune ONLY (never re-run on sealed). Parameter count is unchanged (937,385 incl. 5,184 class-mean params).",
        "params": 937385,
        "fp32_final_pt_bytes": fp32_file_bytes,
        "fp16_final_pt_bytes": fp16_file_bytes,
        "size_reduction_pct": round((1.0 - fp16_file_bytes / fp32_file_bytes) * 100.0, 2),
        "fp32_model_only_bytes": sizes_32,
        "fp16_model_only_bytes": sizes_16,
        "fp32_metrics_val_tune": met_32,
        "fp16_metrics_val_tune": met_16,
        "delta_fp16_minus_fp32": {k: round(met_16[k] - met_32[k], 6) for k in met_32},
    }
    print(f"FP16 size: {fp32_file_bytes:,} B -> {fp16_file_bytes:,} B (-{out['size_reduction_pct']:.2f}%)")
    print("FP16 - FP32 metric deltas (val+tune):", json.dumps(out["delta_fp16_minus_fp32"], indent=2))
    return out


def main() -> int:
    failsafe = plot_night_stress_test()
    fp16 = evaluate_fp16_on_val_and_tune()
    report = {"night_stress_failsafe": failsafe, "fp16_size_reduction": fp16}
    (RESULTS_DIR / "phase6_bonus.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved results/night_stress_test.png and results/phase6_bonus.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
