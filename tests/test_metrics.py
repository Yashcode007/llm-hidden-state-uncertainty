"""Unit tests for src/metrics.py (README Section 11)."""

import numpy as np
from sklearn.metrics import roc_auc_score

from src.metrics import (
    acc_at_coverage,
    compute_ace,
    compute_aurc,
    compute_auroc,
    compute_brier,
    compute_ece,
    compute_oracle_aurc,
    fit_temperature,
    paired_bootstrap_delta_ci,
    bootstrap_ci,
    softmax_logits,
)


def test_perfect_calibration() -> None:
    rng = np.random.default_rng(0)
    conf = rng.uniform(0.0, 1.0, size=200_000)
    y = rng.binomial(1, conf)
    ece = compute_ece(conf, y, n_bins=15)
    assert ece < 0.01, f"Expected ECE < 0.01, got {ece}"
    ace = compute_ace(conf, y, n_bins=15)
    assert ace < 0.01, f"Expected ACE < 0.01, got {ace}"


def test_constant_overconfidence() -> None:
    n = 1000
    conf = np.full(n, 0.9)
    y = np.array([1] * 600 + [0] * 400, dtype=np.int64)
    ece = compute_ece(conf, y, n_bins=15)
    brier = compute_brier(conf, y)
    assert abs(ece - 0.30) < 1e-9
    assert abs(brier - 0.33) < 1e-9


def test_auroc_properties() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=500)
    conf = rng.uniform(0, 1, size=500)
    assert abs(compute_auroc(conf, y) - roc_auc_score(y, conf)) < 1e-12

    conf_perfect = y.astype(float) + rng.uniform(0, 1e-4, size=500)
    assert abs(compute_auroc(conf_perfect, y) - 1.0) < 1e-12

    conf_const = np.full(500, 0.5)
    assert abs(compute_auroc(conf_const, y) - 0.5) < 1e-12

    # Single class -> NaN
    assert np.isnan(compute_auroc(conf, np.ones(500, dtype=int)))


def test_temperature_scaling() -> None:
    rng = np.random.default_rng(2)
    n = 20_000
    true_logits = rng.normal(0.0, 1.0, size=(n, 4))
    probs = softmax_logits(true_logits, temperature=1.0)
    gold = np.array([rng.choice(4, p=p) for p in probs])
    overconfident_logits = true_logits * 3.0
    t_hat = fit_temperature(overconfident_logits, gold)
    assert abs(t_hat - 3.0) < 0.3, f"Expected T ~ 3.0, got {t_hat}"
    preds_before = np.argmax(overconfident_logits, axis=1)
    preds_after = np.argmax(overconfident_logits / t_hat, axis=1)
    assert np.array_equal(preds_before, preds_after)


def test_aurc_and_oracle() -> None:
    rng = np.random.default_rng(3)
    y = rng.binomial(1, 0.6, size=2000)
    rand_conf = rng.uniform(0.0, 1.0, size=2000)
    aurc_oracle = compute_oracle_aurc(y)
    aurc_rand = compute_aurc(rand_conf, y)
    assert aurc_oracle <= aurc_rand
    # Analytic oracle AURC for accuracy p with no zero-coverage tail risk:
    # For oracle conf=y (values 1 and 0), risk=0 for coverage in (0, p], then rises to 1-p at cov=1:
    # Exact curve has point (p, risk=0) and point (1, risk=1-p), trapezoid area = 0.5 * (1 - p)^2
    p = float(np.mean(y))
    analytic = 0.5 * ((1.0 - p) ** 2)
    assert abs(aurc_oracle - analytic) < 1e-9
    assert acc_at_coverage(y.astype(float), y, 0.5) == 1.0


def test_bootstrap_ci_contains_point() -> None:
    rng = np.random.default_rng(4)
    conf = rng.uniform(0.2, 0.9, size=500)
    y = rng.binomial(1, conf)
    pt, lo, hi = bootstrap_ci(y, conf, compute_auroc, n_resamples=200, seed=0)
    assert lo <= pt <= hi
    d, d_lo, d_hi, _ = paired_bootstrap_delta_ci(y, conf, np.full_like(conf, 0.5), compute_auroc, n_resamples=200, seed=0)
    assert d_lo <= d <= d_hi
