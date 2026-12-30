"""Open-set familiarity scoring, calibration, thresholds, and metrics (pure NumPy).

Higher familiarity score => more familiar.
Decision rule: finite(score) and finite(tau) and score >= tau => "skip", else "record".
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

SCORE_METHODS: Tuple[str, ...] = ("msp", "temp_msp", "max_logit", "energy", "cosine")


def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """Numerically stable log-sum-exp."""
    arr = np.asarray(x, dtype=np.float64)
    m = np.max(arr, axis=axis, keepdims=True)
    # Guard against -inf rows without warnings.
    m_safe = np.where(np.isfinite(m), m, 0.0)
    shifted = np.exp(arr - m_safe)
    out = m_safe + np.log(np.sum(shifted, axis=axis, keepdims=True))
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def softmax(logits: np.ndarray, temperature: float = 1.0, axis: int = -1) -> np.ndarray:
    """Numerically stable temperature-scaled softmax."""
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    m = np.max(scaled, axis=axis, keepdims=True)
    exps = np.exp(scaled - m)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def score_msp(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Max softmax probability (optionally temperature-scaled)."""
    probs = softmax(logits, temperature=temperature, axis=-1)
    return np.max(probs, axis=-1).astype(np.float64)


def score_max_logit(logits: np.ndarray) -> np.ndarray:
    """Maximum raw logit."""
    return np.max(np.asarray(logits, dtype=np.float64), axis=-1)


def score_energy(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Energy-based familiarity score: T * logsumexp(logits / T). Higher = more familiar."""
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    scaled = np.asarray(logits, dtype=np.float64) / float(temperature)
    return float(temperature) * logsumexp(scaled, axis=-1)


def compute_class_means(
    features: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute L2-normalized class prototype means from training-split penultimate features."""
    feats = np.asarray(features, dtype=np.float64)
    lbls = np.asarray(labels, dtype=np.int64)
    if feats.ndim != 2:
        raise ValueError(f"Expected 2D features (N, D), got {feats.shape}")
    means = np.zeros((num_classes, feats.shape[1]), dtype=np.float64)
    for c in range(num_classes):
        mask = lbls == c
        if not np.any(mask):
            raise ValueError(f"No samples provided for class {c}.")
        mu = feats[mask].mean(axis=0)
        norm = np.linalg.norm(mu)
        if norm <= 1e-12:
            raise ValueError(f"Degenerate zero-norm mean feature for class {c}.")
        means[c] = mu / norm
    return means.astype(np.float32)


def score_cosine(features: np.ndarray, class_means: np.ndarray) -> np.ndarray:
    """Cosine similarity to the nearest class mean prototype."""
    f = np.asarray(features, dtype=np.float64)
    m = np.asarray(class_means, dtype=np.float64)
    single = f.ndim == 1
    if single:
        f = f[None, :]
    f_norm = np.linalg.norm(f, axis=1, keepdims=True)
    m_norm = np.linalg.norm(m, axis=1, keepdims=True)
    f_unit = np.divide(f, np.where(f_norm > 1e-12, f_norm, 1.0))
    m_unit = np.divide(m, np.where(m_norm > 1e-12, m_norm, 1.0))
    sims = f_unit @ m_unit.T
    best = np.max(sims, axis=1)
    # Zero-norm feature vector cannot be scored reliably -> NaN (fail-safe record).
    best = np.where((f_norm[:, 0] > 1e-12) & np.isfinite(best), best, np.nan)
    return best[0] if single else best


def compute_score(
    logits: np.ndarray,
    method: str,
    temperature: float = 1.0,
    features: np.ndarray | None = None,
    class_means: np.ndarray | None = None,
) -> np.ndarray:
    """Dispatch familiarity score calculation by method name."""
    key = method.strip().lower()
    if key == "msp":
        return score_msp(logits, temperature=1.0)
    if key == "temp_msp":
        return score_msp(logits, temperature=temperature)
    if key == "max_logit":
        return score_max_logit(logits)
    if key == "energy":
        return score_energy(logits, temperature=temperature)
    if key == "cosine":
        if features is None or class_means is None:
            raise ValueError("cosine scoring requires both features and class_means.")
        return score_cosine(features, class_means)
    raise ValueError(f"Unknown score method '{method}'. Expected one of {SCORE_METHODS}.")


def nll_loss(logits: np.ndarray, labels: np.ndarray, temperature: float = 1.0) -> float:
    """Negative log-likelihood (cross-entropy) of logits at given temperature."""
    arr = np.asarray(logits, dtype=np.float64) / float(temperature)
    lbls = np.asarray(labels, dtype=np.int64)
    lse = logsumexp(arr, axis=-1)
    target_logits = arr[np.arange(len(lbls)), lbls]
    return float(np.mean(lse - target_logits))


def expected_calibration_error(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float = 1.0,
    n_bins: int = 15,
) -> float:
    """Compute top-label Expected Calibration Error (ECE)."""
    probs = softmax(logits, temperature=temperature, axis=-1)
    conf = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    correct = (preds == np.asarray(labels, dtype=np.int64)).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(correct[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def fit_temperature(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    t_min: float = 0.05,
    t_max: float = 10.0,
) -> float:
    """Fit scalar temperature T > 0 by minimizing NLL on familiar validation (pure NumPy)."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    if logits.shape[0] == 0:
        raise ValueError("val_logits must be non-empty.")

    def _obj(log_t: float) -> float:
        return nll_loss(logits, labels, temperature=math.exp(log_t))

    lo_all = math.log(t_min)
    hi_all = math.log(t_max)
    grid = np.linspace(lo_all, hi_all, 121)
    vals = [_obj(float(g)) for g in grid]
    best_idx = int(np.argmin(vals))

    a = float(grid[max(0, best_idx - 1)])
    b = float(grid[min(len(grid) - 1, best_idx + 1)])

    # Golden-section refinement in log-T space.
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, fd = _obj(c), _obj(d)
    for _ in range(50):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc = _obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd = _obj(d)
    return float(math.exp(0.5 * (a + b)))


def compute_threshold(val_scores: np.ndarray, budget: float = 0.10) -> float:
    """Compute global threshold tau = quantile(val_scores, budget) from familiar val scores."""
    scores = np.asarray(val_scores, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("val_scores must be non-empty.")
    if not (0.0 <= budget <= 1.0):
        raise ValueError(f"budget must be in [0, 1], got {budget}")
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return float("nan")
    return float(np.quantile(finite, budget))


def compute_per_class_thresholds(
    val_scores: np.ndarray,
    val_preds: np.ndarray,
    num_classes: int,
    budget: float = 0.10,
) -> np.ndarray:
    """Compute per-predicted-class tau at given budget, falling back to global tau if empty."""
    scores = np.asarray(val_scores, dtype=np.float64)
    preds = np.asarray(val_preds, dtype=np.int64)
    global_tau = compute_threshold(scores, budget=budget)
    taus = np.full(num_classes, global_tau, dtype=np.float64)
    for c in range(num_classes):
        mask = (preds == c) & np.isfinite(scores)
        if np.any(mask):
            taus[c] = float(np.quantile(scores[mask], budget))
    return taus


def decide(score: float, tau: float) -> str:
    """Fail-safe camera decision: 'skip' if finite score >= finite tau, else 'record'."""
    try:
        s = float(score)
        t = float(tau)
    except (TypeError, ValueError):
        return "record"
    if not (math.isfinite(s) and math.isfinite(t)):
        return "record"
    return "skip" if s >= t else "record"


def decide_batch(scores: np.ndarray, tau: float) -> np.ndarray:
    """Vectorized fail-safe decision returning boolean array where True = skip, False = record."""
    s = np.asarray(scores, dtype=np.float64)
    if not math.isfinite(float(tau)):
        return np.zeros(s.shape, dtype=bool)
    return np.isfinite(s) & (s >= float(tau))


def compute_auroc(familiar_scores: np.ndarray, unfamiliar_scores: np.ndarray) -> float:
    """Compute AUROC (higher score = more familiar) using Mann-Whitney U with tie handling."""
    pos = np.asarray(familiar_scores, dtype=np.float64)
    neg = np.asarray(unfamiliar_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Both familiar_scores and unfamiliar_scores must be non-empty.")

    # Fail-safe ordering: non-finite scores treated as strictly lowest (most unfamiliar).
    pos = np.where(np.isfinite(pos), pos, -np.inf)
    neg = np.where(np.isfinite(neg), neg, -np.inf)

    combined = np.concatenate([pos, neg])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]

    n = sorted_vals.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank for ties
        ranks[i:j] = avg_rank
        i = j

    inv_ranks = np.empty(n, dtype=np.float64)
    inv_ranks[order] = ranks

    n_pos = pos.size
    n_neg = neg.size
    rank_sum_pos = float(np.sum(inv_ranks[:n_pos]))
    u = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return float(u / (n_pos * n_neg))


def compute_fpr_at_tpr(
    familiar_scores: np.ndarray,
    unfamiliar_scores: np.ndarray,
    target_tpr: float = 0.95,
) -> float:
    """FPR@target_tpr where unfamiliar is the positive class (report only; never tunes tau).

    Flags frames with score < threshold as unfamiliar (record). Finds the lowest threshold
    catching at least target_tpr of unfamiliar frames and reports the share of familiar
    frames recorded.
    """
    fam = np.asarray(familiar_scores, dtype=np.float64)
    unf = np.asarray(unfamiliar_scores, dtype=np.float64)
    if fam.size == 0 or unf.size == 0:
        raise ValueError("Both familiar_scores and unfamiliar_scores must be non-empty.")

    fam = np.where(np.isfinite(fam), fam, -np.inf)
    unf = np.where(np.isfinite(unf), unf, -np.inf)

    # Candidate decision rule: record if score <= thr.
    sorted_unf = np.sort(unf)
    k = int(math.ceil(target_tpr * sorted_unf.size))
    k = max(1, min(sorted_unf.size, k))
    thr = sorted_unf[k - 1]
    return float(np.mean(fam <= thr))
