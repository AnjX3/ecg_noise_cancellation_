"""Synthetic ECG-like recordings with reference-correlated interference.

Every signal produced here is SYNTHETIC. The waveform is a sum of Gaussian
pulses that loosely resemble P, QRS and T features; it is not a physiological
ECG simulator and supports no clinical claim.

The default call of :func:`make_recording` reproduces the generator given in
the course mathematical guide (Track B, page 3) sample for sample. Two optional
stress settings are added on top of it:

* ``leakage``: part of the clean ECG leaks into the reference, r <- r + c*s.
* ``pathway_change_at``: the unknown interference pathway switches to
  ``pathway_after`` part-way through the recording.

Signal model (sample index n, fs samples per second):

    d[n] = s[n] + v[n] + small sensor noise      measured ECG
    v[n] = sum_k p[k] * r_src[n - k]              interference via pathway p
    r[n] = r_src[n] (+ leakage * s[n])            reference seen by the filter
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: Default sample rate in samples per second (Hz).
FS = 250

#: Interference pathway from the guide: v[n] = 0.35 r[n] - 0.15 r[n-1] + 0.08 r[n-2].
PATHWAY = np.array([0.35, -0.15, 0.08])

#: Different pathway used after a mid-recording change (stress case).
PATHWAY_AFTER = np.array([-0.30, 0.20, 0.10])

#: Independent whole-recording seed ranges for development, validation and test.
SPLITS = {
    "dev": tuple(range(0, 20)),
    "val": tuple(range(100, 110)),
    "test": tuple(range(1000, 1020)),
}

# (amplitude, time offset from beat in s, width in s) for P, Q, R, S, T pulses.
_PULSES = (
    (0.12, -0.18, 0.035),
    (-0.15, -0.035, 0.012),
    (1.0, 0.0, 0.016),
    (-0.25, 0.035, 0.014),
    (0.30, 0.24, 0.065),
)


@dataclass(frozen=True)
class Recording:
    """One synthetic recording. All arrays are 1-D with the same length L.

    Attributes:
        clean: true ECG s[n], shape (L,). Used ONLY for evaluation.
        measured: measured signal d[n], shape (L,). Input to the filter.
        reference: reference signal r[n], shape (L,). Input to the filter.
        fs: sample rate in Hz.
        seed: random seed that generated the recording.
        scale: amplitude scale of the reference noise source.
    """

    clean: np.ndarray
    measured: np.ndarray
    reference: np.ndarray
    fs: int
    seed: int
    scale: float


def _clean_ecg(rng: np.random.Generator, t: np.ndarray, seconds: float) -> np.ndarray:
    """Return a pulse-based ECG-like waveform sampled at times ``t`` (seconds)."""
    clean = np.zeros_like(t)
    interval = rng.uniform(0.75, 1.05)  # seconds between beats
    for beat in np.arange(0.6, seconds - 0.4, interval):
        for amplitude, offset, width in _PULSES:
            clean += amplitude * np.exp(-0.5 * ((t - beat - offset) / width) ** 2)
    return clean


def make_recording(
    seed: int,
    seconds: float = 12.0,
    fs: int = FS,
    scale: float = 1.0,
    leakage: float = 0.0,
    pathway_change_at: float | None = None,
    pathway_after: np.ndarray = PATHWAY_AFTER,
) -> Recording:
    """Generate one synthetic recording.

    Args:
        seed: seed for ``numpy.random.default_rng``; same seed -> same recording.
        seconds: duration in seconds.
        fs: sample rate in Hz.
        scale: amplitude of the reference noise source (50 Hz hum + white noise).
        leakage: fraction c of the clean ECG added to the reference (0 = none).
        pathway_change_at: time in seconds at which the interference pathway
            switches from :data:`PATHWAY` to ``pathway_after``; ``None`` = never.
        pathway_after: pathway coefficients used after the change.

    Returns:
        A :class:`Recording` whose arrays all have length ``int(seconds * fs)``.
    """
    if seconds <= 0 or fs <= 0:
        raise ValueError("seconds and fs must be positive")
    if scale < 0 or leakage < 0:
        raise ValueError("scale and leakage must be non-negative")

    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    clean = _clean_ecg(rng, t, seconds)

    # Noise source: mains hum with random phase plus white noise.
    phase = rng.uniform(0, 2 * np.pi)
    source = scale * (np.sin(2 * np.pi * 50 * t + phase) + 0.2 * rng.normal(size=len(t)))

    # Interference reaching the ECG electrodes through an unknown pathway.
    interference = np.convolve(source, PATHWAY, mode="full")[: len(t)]
    if pathway_change_at is not None:
        start = int(round(pathway_change_at * fs))
        after = np.convolve(source, np.asarray(pathway_after, float), mode="full")[: len(t)]
        interference[start:] = after[start:]

    measured = clean + interference
    measured += 0.02 * rng.normal(size=len(t))

    # Leakage affects only what the reference sensor records, not the interference.
    reference = source + leakage * clean
    return Recording(clean, measured, reference, fs, seed, scale)
