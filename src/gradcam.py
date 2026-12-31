"""Grad-CAM visualization for the last Conv2d layer of a PyTorch model.

Note: Grad-CAM highlights image regions contributing to the target logit — it shows
where the network looked, NOT proof of why it failed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.models import get_last_conv_layer
from src.preprocess import IMAGE_SIZE, letterbox_rgb, preprocess_pil


def compute_gradcam(
    model: nn.Module,
    image_pil: Image.Image,
    target_class: int | None = None,
    size: int = IMAGE_SIZE,
) -> Tuple[np.ndarray, int]:
    """Compute normalized Grad-CAM heatmap [0, 1] of shape (size, size) and predicted class."""
    model.eval()
    device = next(model.parameters()).device
    layer = get_last_conv_layer(model)

    acts = []
    grads = []

    def _fwd_hook(_m, _inp, out):
        acts.append(out)

    def _bwd_hook(_m, _grad_in, grad_out):
        grads.append(grad_out[0])

    h_f = layer.register_forward_hook(_fwd_hook)
    h_b = layer.register_full_backward_hook(_bwd_hook)
    try:
        arr = preprocess_pil(image_pil, size=size)
        x = torch.from_numpy(arr[None, ...]).to(device)
        x.requires_grad_(True)
        model.zero_grad(set_to_none=True)
        logits = model(x)
        pred_idx = int(logits.argmax(dim=1).item())
        cls_idx = pred_idx if target_class is None else int(target_class)
        score = logits[0, cls_idx]
        score.backward()

        a = acts[0].detach()[0]   # (C, H, W)
        g = grads[0].detach()[0]  # (C, H, W)
        weights = g.mean(dim=(1, 2), keepdim=True)
        cam = torch.relu((weights * a).sum(dim=0))
        if float(cam.max().item()) > 1e-8:
            cam = cam / cam.max()
        cam_up = F.interpolate(cam[None, None, ...], size=(size, size), mode="bilinear", align_corners=False)[0, 0]
        heatmap = np.clip(cam_up.cpu().numpy(), 0.0, 1.0)
    finally:
        h_f.remove()
        h_b.remove()
        model.zero_grad(set_to_none=True)

    return heatmap, pred_idx


def overlay_gradcam_pil(
    image_pil: Image.Image,
    heatmap: np.ndarray,
    size: int = IMAGE_SIZE,
    alpha: float = 0.45,
) -> Image.Image:
    """Create side-by-side (letterboxed input | jet Grad-CAM overlay) image."""
    import matplotlib

    base = np.asarray(letterbox_rgb(image_pil, size=size), dtype=np.float32) / 255.0
    cmap = matplotlib.colormaps["jet"]
    color = cmap(np.clip(heatmap, 0.0, 1.0))[:, :, :3].astype(np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * color, 0.0, 1.0)

    left = Image.fromarray((base * 255.0).astype(np.uint8), mode="RGB")
    right = Image.fromarray((blended * 255.0).astype(np.uint8), mode="RGB")
    canvas = Image.new("RGB", (size * 2 + 4, size), (24, 24, 24))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (size + 4, 0))
    return canvas


def save_gradcam_panel(
    examples: list[dict],
    model: nn.Module,
    out_png: Path,
    title: str,
    size: int = 160,
) -> Path | None:
    """Render a vertical/grid panel of Grad-CAM mistake examples with captions."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not examples:
        return None

    n = len(examples)
    fig, axes = plt.subplots(n, 2, figsize=(7.0, 2.55 * n))
    if n == 1:
        axes = np.array([axes])
    fig.suptitle(title + "\n(Grad-CAM shows where the network looked, not proof of why it failed)", fontsize=10)

    for i, ex in enumerate(examples):
        with Image.open(ex["abs_path"]) as im:
            boxed = letterbox_rgb(im, size=IMAGE_SIZE)
            heatmap, _ = compute_gradcam(model, boxed, target_class=ex["pred_idx"], size=IMAGE_SIZE)
            base = np.asarray(boxed, dtype=np.float32) / 255.0
        cmap = matplotlib.colormaps["jet"]
        color = cmap(np.clip(heatmap, 0.0, 1.0))[:, :, :3]
        overlay = np.clip(0.55 * base + 0.45 * color, 0.0, 1.0)

        axes[i, 0].imshow(base)
        axes[i, 0].axis("off")
        axes[i, 0].set_title(
            f"true={ex['label']} ({ex['source']})\nnearest={ex['nearest_class']} conf={ex['confidence']:.2f}",
            fontsize=8,
        )
        axes[i, 1].imshow(overlay)
        axes[i, 1].axis("off")
        axes[i, 1].set_title(
            f"score={ex['score']:.4f} vs τ={ex['tau']:.4f} → {ex['decision']}\n{ex['path']}",
            fontsize=7,
        )

    fig.tight_layout(rect=(0, 0, 1, 0.96 if n > 1 else 0.88))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    return out_png
