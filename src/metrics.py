"""Phase 6: Calibration and discrimination metrics library (README Section 11)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_auc_score


def compute_accuracy(y: np.ndarray) -> float:
    """Return mean binary correctness."""
    y_arr = np.asarray(y, dtype=np.float64)
    return float(np.mean(y_arr))


def compute_ece(conf: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error using n_bins equal-width bins over [0, 1]."""
    c = np.asarray(conf, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(c)
    if n == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        if b == 0:
            mask = (c >= lo) & (c <= hi)
        else:
            mask = (c > lo) & (c <= hi)
        nb = int(np.sum(mask))
        if nb > 0:
            ece += (nb / n) * abs(float(np.mean(y_arr[mask])) - float(np.mean(c[mask])))
    return float(ece)


def compute_ace(conf: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Adaptive Calibration Error using n_bins equal-mass (quantile) bins."""
    c = np.asarray(conf, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(c)
    if n == 0:
        return float("nan")
    order = np.argsort(c, kind="mergesort")
    c_sorted = c[order]
    y_sorted = y_arr[order]
    bins = np.array_split(np.arange(n), n_bins)
    ace = 0.0
    for idx in bins:
        if len(idx) > 0:
            ace += (len(idx) / n) * abs(float(np.mean(y_sorted[idx])) - float(np.mean(c_sorted[idx])))
    return float(ace)


def compute_brier(conf: np.ndarray, y: np.ndarray) -> float:
    """Brier score: mean squared difference between confidence and binary correctness."""
    c = np.asarray(conf, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    return float(np.mean((c - y_arr) ** 2))


def compute_auroc(conf: np.ndarray, y: np.ndarray) -> float:
    """Area under ROC curve; returns NaN if only one class is present in y."""
    c = np.asarray(conf, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.int64)
    if len(np.unique(y_arr)) < 2:
        return float("nan")
    return float(roc_auc_score(y_arr, c))


def softmax_logits(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Compute row-wise softmax(logits / temperature) in float64."""
    z = np.asarray(logits, dtype=np.float64) / float(temperature)
    z = z - np.max(z, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def compute_nll(logits: np.ndarray, gold_idx: np.ndarray, temperature: float = 1.0) -> float:
    """Mean multiclass negative log-likelihood of gold_idx under softmax(logits / T)."""
    probs = softmax_logits(logits, temperature=temperature)
    idx = np.asarray(gold_idx, dtype=np.int64)
    p_gold = np.clip(probs[np.arange(len(idx)), idx], 1e-12, 1.0)
    return float(-np.mean(np.log(p_gold)))


def fit_temperature(logits: np.ndarray, gold_idx: np.ndarray) -> float:
    """Fit scalar temperature T in [0.05, 20.0] minimizing dev NLL."""
    z = np.asarray(logits, dtype=np.float64)
    g = np.asarray(gold_idx, dtype=np.int64)
    res = minimize_scalar(
        lambda log_t: compute_nll(z, g, temperature=float(np.exp(log_t))),
        bounds=(float(np.log(0.05)), float(np.log(20.0))),
        method="bounded",
    )
    return float(np.exp(res.x))


def accuracy_coverage_curve(conf: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (coverages, selective_accuracies, thresholds) at unique descending thresholds."""
    c = np.asarray(conf, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    n = len(c)
    order = np.argsort(-c, kind="mergesort")
    c_sorted = c[order]
    y_sorted = y_arr[order]

    # Group ties: take the last index for each unique confidence value
    is_last = np.empty(n, dtype=bool)
    is_last[:-1] = c_sorted[:-1] != c_sorted[1:]
    is_last[-1] = True
    tie_ends = np.flatnonzero(is_last)

    cum_correct = np.cumsum(y_sorted)
    counts = tie_ends + 1
    coverages = counts / float(n)
    sel_accs = cum_correct[tie_ends] / counts.astype(np.float64)
    thresholds = c_sorted[tie_ends]
    return coverages, sel_accs, thresholds


def compute_aurc(conf: np.ndarray, y: np.ndarray) -> float:
    """Area under risk-coverage curve over coverage in (0, 1] using trapezoid rule."""
    coverages, sel_accs, _ = accuracy_coverage_curve(conf, y)
    risks = 1.0 - sel_accs
    # Prepend coverage=0 with first risk value so integration covers (0, 1] cleanly
    cov_full = np.concatenate(([0.0], coverages))
    risk_full = np.concatenate(([risks[0]], risks))
    return float(np.trapezoid(risk_full, cov_full))


def compute_oracle_curve(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Oracle accuracy-coverage curve using conf = y."""
    y_arr = np.asarray(y, dtype=np.float64)
    return accuracy_coverage_curve(y_arr, y_arr)


def compute_oracle_aurc(y: np.ndarray) -> float:
    """Analytic/curve lower bound AURC using conf = y."""
    y_arr = np.asarray(y, dtype=np.float64)
    return compute_aurc(y_arr, y_arr)


def acc_at_coverage(conf: np.ndarray, y: np.ndarray, target_cov: float) -> float:
    """Selective accuracy at the highest threshold (smallest coverage) achieving coverage >= target_cov."""
    coverages, sel_accs, _ = accuracy_coverage_curve(conf, y)
    idx = np.flatnonzero(coverages >= target_cov - 1e-12)
    if len(idx) == 0:
        return float(sel_accs[-1])
    return float(sel_accs[idx[0]])


def bootstrap_ci(
    y: np.ndarray,
    conf: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_lo_2.5, ci_hi_97.5) via bootstrap resampling."""
    c = np.asarray(conf, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    point = float(metric_fn(c, y_arr))
    rng = np.random.default_rng(seed)
    n = len(y_arr)
    vals = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        vals[i] = metric_fn(c[idx], y_arr[idx])
    valid = vals[~np.isnan(vals)]
    if len(valid) == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(valid, [2.5, 97.5])
    return point, float(lo), float(hi)


def paired_bootstrap_delta_ci(
    y: np.ndarray,
    conf_a: np.ndarray,
    conf_b: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float, bool]:
    """Paired bootstrap CI for metric(conf_a, y) - metric(conf_b, y) using identical indices."""
    ca = np.asarray(conf_a, dtype=np.float64)
    cb = np.asarray(conf_b, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    delta = float(metric_fn(ca, y_arr) - metric_fn(cb, y_arr))

    rng = np.random.default_rng(seed)
    n = len(y_arr)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = metric_fn(ca[idx], y_arr[idx]) - metric_fn(cb[idx], y_arr[idx])
    valid = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(valid, [2.5, 97.5])
    sig = bool((lo > 0.0) or (hi < 0.0))
    return delta, float(lo), float(hi), sig
