"""Confirmatory paired statistics: exact McNemar test, bootstrap CI, Wilson CI."""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def _binom_cdf_le(k: int, n: int) -> float:
    """Exact two-sided binomial tail probability sum_{i=0}^k C(n, i) * 0.5^n."""
    if n <= 0:
        return 1.0
    k = min(k, n - k)
    # Use log-gamma for numerical stability at large n
    log_half_n = -n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    total = 0.0
    for i in range(k + 1):
        log_term = log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        total += math.exp(log_term)
    return min(1.0, 2.0 * total)


def mcnemar_exact(baseline_correct: Sequence[bool], method_correct: Sequence[bool]) -> dict:
    """Exact two-sided McNemar test + paired accuracy delta."""
    b = np.asarray(baseline_correct, dtype=bool)
    m = np.asarray(method_correct, dtype=bool)
    if len(b) != len(m):
        raise ValueError("Paired arrays must have equal length")
    n = len(b)
    wins = int(np.sum((~b) & m))
    losses = int(np.sum(b & (~m)))
    discordant = wins + losses
    p_val = _binom_cdf_le(min(wins, losses), discordant) if discordant > 0 else 1.0
    acc_b = float(np.mean(b)) if n > 0 else 0.0
    acc_m = float(np.mean(m)) if n > 0 else 0.0
    return {
        "n": n,
        "baseline_acc": acc_b,
        "method_acc": acc_m,
        "delta_pp": 100.0 * (acc_m - acc_b),
        "wins": wins,
        "losses": losses,
        "net_wins": wins - losses,
        "mcnemar_p": p_val,
    }


def paired_bootstrap_ci(
    baseline_correct: Sequence[bool],
    method_correct: Sequence[bool],
    n_resamples: int = 5000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Non-parametric paired bootstrap CI on accuracy delta (percentage points)."""
    diff = np.asarray(method_correct, dtype=np.float64) - np.asarray(baseline_correct, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean_delta_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = np.mean(diff[idx], axis=1) * 100.0
    lo, hi = np.quantile(boot_means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "mean_delta_pp": float(np.mean(diff) * 100.0),
        "ci_low_pp": float(lo),
        "ci_high_pp": float(hi),
    }


def wilson_ci(correct: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p = correct / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
