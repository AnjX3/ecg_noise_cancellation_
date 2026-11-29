"""MODIFICATION: normalised LMS (NLMS) reference-noise canceller.

The only change from the baseline (``src/baseline.py``) is the step size in the
coefficient update. LMS uses a fixed step mu:

    w[n+1] = w[n] + mu * e[n] * x[n]

NLMS divides the step by the current energy of the reference taps:

    w[n+1] = w[n] + mu_tilde / (delta + ||x[n]||^2) * e[n] * x[n],  0 < mu_tilde < 2

where ||x[n]||^2 = sum_j r[n-j]^2 and delta >= 0 is a small regulariser that
avoids division by zero when the reference is silent. Prediction y[n] = w.x[n]
and the residual e[n] = d[n] - y[n] are unchanged.

Why it may help (hypothesis): the stable range of the LMS step depends on the
reference power, so a mu tuned at one reference scale can adapt too slowly at a
smaller scale or diverge at a larger one. NLMS makes the update invariant to
the reference scale (exactly so when delta = 0).
Where it may hurt: when the reference is weak relative to delta the steps
shrink; with delta too small, short silent stretches give very large steps.
Extra cost: one length-M dot product per sample (still O(M)).

Prior work (not novel): J. Nagumo and A. Noda, "A learning method for system
identification," IEEE Trans. Automatic Control, 12(3), 282-287, 1967;
S. Haykin, *Adaptive Filter Theory*, Prentice Hall (NLMS chapter).

Ablation: ``normaliser="fixed"`` replaces the live energy ||x[n]||^2 with a
constant chosen in advance (e.g. its average on validation data). That is plain
LMS with mu = mu_tilde / (delta + fixed_energy), so it switches off only the
sample-by-sample normalisation while keeping every other decision.
"""

from __future__ import annotations

import numpy as np

from src.baseline import FilterResult, validate_signals


def nlms_filter(
    measured,
    reference,
    num_taps: int,
    step_size: float,
    delta: float = 1e-6,
    normaliser: str = "adaptive",
    fixed_energy: float | None = None,
    keep_history: bool = False,
) -> FilterResult:
    """Run the normalised LMS adaptive noise canceller.

    Args:
        measured: d[n], measured ECG, shape (L,).
        reference: r[n], reference noise measurement, shape (L,).
        num_taps: filter length M >= 1.
        step_size: normalised step mu_tilde, with 0 < mu_tilde < 2.
        delta: regulariser delta >= 0 added to the tap energy.
        normaliser: ``"adaptive"`` (NLMS, uses ||x[n]||^2) or ``"fixed"``
            (ablation, uses ``fixed_energy`` for every sample).
        fixed_energy: constant energy for the ablation; required when
            ``normaliser="fixed"``.
        keep_history: also return the weight vector after every sample.

    Returns:
        :class:`~src.baseline.FilterResult`. Inputs are never modified. If the
        denominator is exactly zero (silent reference and delta = 0) the update
        is skipped for that sample.
    """
    d, r = validate_signals(measured, reference, num_taps)
    if not 0 < step_size < 2:
        raise ValueError("step_size (mu_tilde) must satisfy 0 < mu_tilde < 2")
    if delta < 0:
        raise ValueError("delta must be non-negative")
    if normaliser == "fixed":
        if fixed_energy is None or fixed_energy < 0:
            raise ValueError("fixed normaliser needs a non-negative fixed_energy")
    elif normaliser != "adaptive":
        raise ValueError("normaliser must be 'adaptive' or 'fixed'")

    length = len(d)
    w = np.zeros(num_taps)
    x = np.zeros(num_taps)  # tap-delay line: x[j] = r[n - j]
    cleaned = np.empty(length)
    interference = np.empty(length)
    history = np.empty((length, num_taps)) if keep_history else None

    for n in range(length):
        x[1:] = x[:-1]
        x[0] = r[n]
        interference[n] = w @ x
        cleaned[n] = d[n] - interference[n]
        # ---- the modification: normalise the step by the tap energy ----
        energy = x @ x if normaliser == "adaptive" else fixed_energy
        denominator = delta + energy
        if denominator > 0:
            w += (step_size / denominator) * cleaned[n] * x
        if history is not None:
            history[n] = w

    return FilterResult(cleaned, interference, w.copy(), history)
