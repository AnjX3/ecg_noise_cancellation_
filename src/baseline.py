"""BASELINE: least-mean-squares (LMS) reference-noise canceller.

Follows Thakor & Zhu (1991) and the course guide (Track B, page 2). At sample n:

    x[n] = [r[n], r[n-1], ..., r[n-M+1]]      reference taps (zeros before n = 0)
    y[n] = w[n] . x[n]                          predicted interference
    e[n] = d[n] - y[n]                          cleaned ECG (the residual)
    w[n+1] = w[n] + mu * e[n] * x[n]            LMS update, w[0] = 0

This minimises J(w) = 1/2 E[(d[n] - w.x[n])^2] by stochastic gradient descent.
Work and memory are O(M) per sample.

Do not change this file after the baseline commit: the modification lives in
``src/modified.py`` so the final comparison always uses this exact baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FilterResult:
    """Output of an adaptive filter run over a recording of length L.

    Attributes:
        cleaned: e[n], the cleaned-ECG estimate, shape (L,).
        interference: y[n], the predicted interference, shape (L,).
        weights: final coefficient vector w, shape (M,).
        weight_history: w[n] after each update, shape (L, M), or ``None`` if
            not requested.
    """

    cleaned: np.ndarray
    interference: np.ndarray
    weights: np.ndarray
    weight_history: np.ndarray | None = None


def validate_signals(measured, reference, num_taps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return float copies-or-views of the inputs after checking shapes and values.

    Raises:
        ValueError: if the signals are not equal-length, finite 1-D arrays, or if
            ``num_taps`` is not a positive integer.
    """
    d = np.asarray(measured, dtype=float)
    r = np.asarray(reference, dtype=float)
    if d.ndim != 1 or r.shape != d.shape:
        raise ValueError("measured and reference must be 1-D arrays of equal length")
    if not (np.all(np.isfinite(d)) and np.all(np.isfinite(r))):
        raise ValueError("signals must contain only finite values")
    if not isinstance(num_taps, (int, np.integer)) or num_taps < 1:
        raise ValueError("num_taps (M) must be a positive integer")
    return d, r


def lms_filter(
    measured,
    reference,
    num_taps: int,
    step_size: float,
    keep_history: bool = False,
) -> FilterResult:
    """Run the LMS adaptive noise canceller.

    Args:
        measured: d[n], measured ECG, shape (L,).
        reference: r[n], reference noise measurement, shape (L,).
        num_taps: filter length M >= 1.
        step_size: mu > 0. Too large diverges; too small adapts slowly.
            Stability roughly needs mu < 2 / (M * mean(r^2)).
        keep_history: also return the weight vector after every sample.

    Returns:
        :class:`FilterResult`. Inputs are never modified.
    """
    d, r = validate_signals(measured, reference, num_taps)
    if not step_size > 0:
        raise ValueError("step_size (mu) must be positive")

    length = len(d)
    w = np.zeros(num_taps)
    x = np.zeros(num_taps)  # tap-delay line: x[j] = r[n - j]
    cleaned = np.empty(length)
    interference = np.empty(length)
    history = np.empty((length, num_taps)) if keep_history else None

    for n in range(length):
        x[1:] = x[:-1]  # shift older samples one place down the delay line
        x[0] = r[n]
        interference[n] = w @ x  # predict before updating
        cleaned[n] = d[n] - interference[n]
        w += step_size * cleaned[n] * x
        if history is not None:
            history[n] = w

    return FilterResult(cleaned, interference, w.copy(), history)
