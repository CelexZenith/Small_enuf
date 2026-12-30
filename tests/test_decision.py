"""Tests for familiarity scoring, calibration, thresholds, and fail-safe decisions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.decision import (
    compute_auroc,
    compute_class_means,
    compute_fpr_at_tpr,
    compute_per_class_thresholds,
    compute_score,
    compute_threshold,
    decide,
    decide_batch,
    expected_calibration_error,
    fit_temperature,
    nll_loss,
    score_cosine,
    score_energy,
    score_max_logit,
    score_msp,
)


def test_decide_is_fail_safe() -> None:
    assert decide(0.8, 0.5) == "skip"
    assert decide(0.5, 0.5) == "skip"
    assert decide(0.499, 0.5) == "record"
    assert decide(float("nan"), 0.5) == "record"
    assert decide(float("inf"), 0.5) == "record"
    assert decide(float("-inf"), 0.5) == "record"
    assert decide(0.9, float("nan")) == "record"
    assert decide(None, 0.5) == "record"  # type: ignore[arg-type]

    batch = decide_batch(np.array([0.8, 0.5, 0.2, np.nan, np.inf]), 0.5)
    assert batch.tolist() == [True, True, False, False, False]


def test_scoring_functions_properties() -> None:
    confident = np.array([[6.0, 0.0, 0.0, 0.0]])
    uniform = np.array([[0.0, 0.0, 0.0, 0.0]])

    assert score_msp(confident)[0] > score_msp(uniform)[0]
    assert score_max_logit(confident)[0] > score_max_logit(uniform)[0]
    assert score_energy(confident, temperature=1.0)[0] > score_energy(uniform, temperature=1.0)[0]

    # Dispatcher matches direct helpers.
    assert np.allclose(compute_score(confident, "msp"), score_msp(confident))
    assert np.allclose(compute_score(confident, "temp_msp", temperature=2.0), score_msp(confident, temperature=2.0))
    assert np.allclose(compute_score(confident, "max_logit"), score_max_logit(confident))
    assert np.allclose(compute_score(confident, "energy", temperature=1.0), score_energy(confident, temperature=1.0))


def test_cosine_score_and_zero_norm_fail_safe() -> None:
    feats = np.array([[1.0, 0.0], [1.1, 0.1], [0.0, 2.0], [0.0, 2.1]])
    labels = np.array([0, 0, 1, 1])
    means = compute_class_means(feats, labels, num_classes=2)
    assert means.shape == (2, 2)
    assert np.allclose(np.linalg.norm(means, axis=1), 1.0, atol=1e-5)

    sim_exact = score_cosine(means[0] * 3.0, means)
    sim_same = score_cosine(np.array([3.0, 0.0]), means)
    sim_ortho = score_cosine(np.array([-1.0, -1.0]), means)
    expected_same = 1.05 / math.sqrt(1.05**2 + 0.05**2)
    assert np.isclose(sim_exact, 1.0, atol=1e-5)
    assert np.isclose(sim_same, expected_same, atol=1e-5)
    assert sim_ortho < 0.0

    sim_zero = score_cosine(np.array([0.0, 0.0]), means)
    assert math.isnan(float(sim_zero))


def test_temperature_scaling_reduces_nll_for_overconfident_logits() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 4, size=300)
    logits = rng.normal(0.0, 1.0, size=(300, 4))
    logits[np.arange(300), labels] += 1.5
    # Artificially overconfident by factor of 5.
    overconfident = logits * 5.0

    nll_before = nll_loss(overconfident, labels, temperature=1.0)
    ece_before = expected_calibration_error(overconfident, labels, temperature=1.0)
    temp = fit_temperature(overconfident, labels)
    nll_after = nll_loss(overconfident, labels, temperature=temp)
    ece_after = expected_calibration_error(overconfident, labels, temperature=temp)

    assert temp > 1.5
    assert nll_after < nll_before
    assert ece_after < ece_before


def test_thresholds_and_per_class_fallback() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    tau = compute_threshold(scores, budget=0.10)
    assert np.isclose(tau, np.quantile(scores, 0.10))

    preds = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    taus = compute_per_class_thresholds(scores, preds, num_classes=3, budget=0.10)
    assert taus[0] < taus[1]
    # Unseen predicted class 2 falls back to global tau.
    assert np.isclose(taus[2], tau)


def test_auroc_and_fpr_at_tpr() -> None:
    fam_perfect = np.array([0.8, 0.9, 1.0])
    unf_perfect = np.array([0.1, 0.2, 0.3])
    assert np.isclose(compute_auroc(fam_perfect, unf_perfect), 1.0)
    assert np.isclose(compute_auroc(unf_perfect, fam_perfect), 0.0)
    assert np.isclose(compute_fpr_at_tpr(fam_perfect, unf_perfect, target_tpr=0.95), 0.0)

    # Identical distributions -> AUROC 0.5 (exact tie handling).
    same = np.array([0.5, 0.5, 0.5])
    assert np.isclose(compute_auroc(same, same), 0.5)

    # Non-finite score fails safe to lowest familiarity.
    assert np.isclose(compute_auroc(np.array([0.5, 0.6]), np.array([np.nan, 0.1])), 1.0)

    with pytest.raises(ValueError):
        compute_auroc(np.array([]), np.array([0.1]))
