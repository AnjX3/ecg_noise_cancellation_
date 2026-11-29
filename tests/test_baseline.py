"""Checks for the LMS baseline (src/baseline.py)."""

import numpy as np
import pytest

from src.baseline import lms_filter
from src.data import PATHWAY, make_recording
from src.metrics import snr_improvement_db


def test_guide_hand_example():
    # Guide page 2: d=[1,1], r=[1,1], M=1, mu=0.5 -> e=[1, 0.5], final w=0.75.
    # n=0: y=0,   e=1,   w = 0   + 0.5*1*1   = 0.5
    # n=1: y=0.5, e=0.5, w = 0.5 + 0.5*0.5*1 = 0.75
    out = lms_filter([1.0, 1.0], [1.0, 1.0], num_taps=1, step_size=0.5)
    np.testing.assert_allclose(out.cleaned, [1.0, 0.5])
    np.testing.assert_allclose(out.weights, [0.75])


def test_two_tap_hand_example():
    # M=2, mu=0.5, d=[1,2], r=[1,1].
    # n=0: x=[1,0], y=0, e=1, w=[0.5, 0]
    # n=1: x=[1,1], y=0.5, e=1.5, w=[0.5+0.75, 0.75]=[1.25, 0.75]
    out = lms_filter([1.0, 2.0], [1.0, 1.0], num_taps=2, step_size=0.5)
    np.testing.assert_allclose(out.cleaned, [1.0, 1.5])
    np.testing.assert_allclose(out.weights, [1.25, 0.75])


def test_zero_reference_leaves_signal_unchanged():
    d = np.random.default_rng(0).normal(size=50)
    out = lms_filter(d, np.zeros(50), num_taps=4, step_size=0.1)
    np.testing.assert_array_equal(out.cleaned, d)
    np.testing.assert_array_equal(out.weights, np.zeros(4))


def test_learns_known_pathway():
    # Pure interference, no ECG: weights should converge to the pathway.
    rng = np.random.default_rng(1)
    r = rng.normal(size=20_000)
    d = np.convolve(r, PATHWAY)[: len(r)]
    out = lms_filter(d, r, num_taps=3, step_size=0.01)
    np.testing.assert_allclose(out.weights, PATHWAY, atol=1e-3)


def test_improves_snr_on_synthetic_ecg():
    rec = make_recording(0)
    out = lms_filter(rec.measured, rec.reference, num_taps=8, step_size=0.01)
    assert snr_improvement_db(out.cleaned, rec.measured, rec.clean, start=rec.fs) > 10


def test_shapes_finite_history_and_no_mutation():
    rec = make_recording(2, seconds=2)
    d, r = rec.measured.copy(), rec.reference.copy()
    out = lms_filter(d, r, num_taps=5, step_size=0.01, keep_history=True)
    assert out.cleaned.shape == out.interference.shape == d.shape
    assert out.weights.shape == (5,)
    assert out.weight_history.shape == (len(d), 5)
    np.testing.assert_array_equal(out.weight_history[-1], out.weights)
    assert np.all(np.isfinite(out.cleaned))
    np.testing.assert_allclose(out.cleaned + out.interference, d)
    np.testing.assert_array_equal(d, rec.measured)
    np.testing.assert_array_equal(r, rec.reference)


def test_too_large_step_diverges():
    # A limiting case documenting the weakness NLMS targets.
    rec = make_recording(0, scale=3.0)
    with np.errstate(over="ignore", invalid="ignore"):
        out = lms_filter(rec.measured, rec.reference, num_taps=8, step_size=0.5)
    assert not np.all(np.isfinite(out.cleaned)) or np.abs(out.cleaned).max() > 1e6


@pytest.mark.parametrize(
    "kwargs",
    [dict(num_taps=0, step_size=0.1), dict(num_taps=2, step_size=0.0), dict(num_taps=2.5, step_size=0.1)],
)
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        lms_filter([1.0, 2.0], [1.0, 2.0], **kwargs)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        lms_filter([1.0, 2.0], [1.0], num_taps=1, step_size=0.1)
