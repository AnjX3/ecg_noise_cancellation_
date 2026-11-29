"""Evaluation metrics for cleaned ECG estimates.

Notation: s is the clean ECG, s_hat an estimate (the filter output e, or the
unfiltered measurement d), and only samples n >= ``start`` are evaluated so the
filter's initial adaptation (warm-up) is excluded. L = number of evaluated samples.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _evaluated(estimate: np.ndarray, clean: np.ndarray, start: int):
    estimate = np.asarray(estimate, dtype=float)
    clean = np.asarray(clean, dtype=float)
    if estimate.shape != clean.shape or estimate.ndim != 1:
        raise ValueError("estimate and clean must be 1-D arrays of equal length")
    if not 0 <= start < len(clean):
        raise ValueError("start must index a sample inside the signal")
    return estimate[start:], clean[start:]


def mse(estimate: np.ndarray, clean: np.ndarray, start: int = 0) -> float:
    """Mean squared error  (1/L) * sum_n (s_hat[n] - s[n])^2  over n >= start."""
    est, ref = _evaluated(estimate, clean, start)
    return float(np.mean((est - ref) ** 2))


def snr_db(estimate: np.ndarray, clean: np.ndarray, start: int = 0) -> float:
    """Signal-to-noise ratio in dB: 10 log10( sum s^2 / sum (s_hat - s)^2 ).

    Larger is better. Returns ``inf`` when the estimate is exact.
    """
    est, ref = _evaluated(estimate, clean, start)
    error_energy = np.sum((est - ref) ** 2)
    if error_energy == 0:
        return float("inf")
    return float(10 * np.log10(np.sum(ref**2) / error_energy))


def snr_improvement_db(
    estimate: np.ndarray, measured: np.ndarray, clean: np.ndarray, start: int = 0
) -> float:
    """SNR gain in dB of the estimate over the unfiltered measurement (larger is better)."""
    return snr_db(estimate, clean, start) - snr_db(measured, clean, start)


def paired_mean_ci(differences, confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean of paired per-recording differences with a Student-t confidence interval.

    Each entry must come from an independent recording (not neighbouring samples),
    so the recordings are the unit of replication.

    Returns:
        (mean, lower, upper). With fewer than two values the interval is (mean, mean).
    """
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("differences must be a non-empty 1-D array of finite values")
    mean = float(x.mean())
    if x.size < 2:
        return mean, mean, mean
    half = stats.t.ppf(0.5 + confidence / 2, df=x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)
    return mean, float(mean - half), float(mean + half)
