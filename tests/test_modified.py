"""Checks for the NLMS modification (src/modified.py)."""

import numpy as np
import pytest

from src.baseline import lms_filter
from src.data import PATHWAY, make_recording
from src.metrics import snr_improvement_db
from src.modified import nlms_filter


def test_hand_example_one_step_fit():
    # d=[1,1], r=[2,2], M=1, mu_tilde=1, delta=0.
    # n=0: y=0, e=1, w = 0 + (1/4)*1*2 = 0.5
    # n=1: y=0.5*2=1, e=0, w unchanged = 0.5
    out = nlms_filter([1.0, 1.0], [2.0, 2.0], num_taps=1, step_size=1.0, delta=0.0)
    np.testing.assert_allclose(out.cleaned, [1.0, 0.0])
    np.testing.assert_allclose(out.weights, [0.5])


def test_hand_example_half_step():
    # Same data, mu_tilde=0.5: w=0.25, then e = 1 - 0.5 = 0.5, w = 0.25 + 0.125*0.5*2 = 0.375
    out = nlms_filter([1.0, 1.0], [2.0, 2.0], num_taps=1, step_size=0.5, delta=0.0)
    np.testing.assert_allclose(out.cleaned, [1.0, 0.5])
    np.testing.assert_allclose(out.weights, [0.375])


def test_invariant_to_reference_scale_when_delta_zero():
    # Key property behind the hypothesis: scaling r by c leaves e unchanged
    # (the weights scale by 1/c). Plain LMS does not have this property.
    rec = make_recording(0, seconds=4)
    a = nlms_filter(rec.measured, rec.reference, 8, 0.05, delta=0.0)
    b = nlms_filter(rec.measured, 3.0 * rec.reference, 8, 0.05, delta=0.0)
    np.testing.assert_allclose(a.cleaned, b.cleaned, atol=1e-9)
    np.testing.assert_allclose(a.weights, 3.0 * b.weights, atol=1e-9)

    lms_a = lms_filter(rec.measured, rec.reference, 8, 0.01)
    lms_b = lms_filter(rec.measured, 3.0 * rec.reference, 8, 0.01)
    assert not np.allclose(lms_a.cleaned, lms_b.cleaned)


def test_fixed_normaliser_ablation_equals_lms():
    # With a constant energy E, NLMS is LMS with mu = mu_tilde / (delta + E).
    rec = make_recording(1, seconds=3)
    nl = nlms_filter(rec.measured, rec.reference, 6, 0.08, delta=0.0,
                     normaliser="fixed", fixed_energy=4.0)
    lms = lms_filter(rec.measured, rec.reference, 6, 0.02)
    np.testing.assert_allclose(nl.cleaned, lms.cleaned, atol=1e-12)


def test_zero_reference_is_safe_and_leaves_signal_unchanged():
    d = np.random.default_rng(0).normal(size=40)
    for delta in (0.0, 1e-6):
        out = nlms_filter(d, np.zeros(40), num_taps=4, step_size=0.5, delta=delta)
        np.testing.assert_array_equal(out.cleaned, d)
        assert np.all(np.isfinite(out.weights))


def test_learns_known_pathway():
    rng = np.random.default_rng(1)
    r = rng.normal(size=5_000)
    d = np.convolve(r, PATHWAY)[: len(r)]
    out = nlms_filter(d, r, num_taps=3, step_size=0.5)
    np.testing.assert_allclose(out.weights, PATHWAY, atol=1e-6)


def test_improves_snr_and_stays_stable_at_large_scale():
    rec = make_recording(0, scale=3.0)
    out = nlms_filter(rec.measured, rec.reference, num_taps=8, step_size=0.05)
    assert np.all(np.isfinite(out.cleaned))
    assert snr_improvement_db(out.cleaned, rec.measured, rec.clean, start=rec.fs) > 10


def test_shapes_and_no_mutation():
    rec = make_recording(2, seconds=2)
    d, r = rec.measured.copy(), rec.reference.copy()
    out = nlms_filter(d, r, num_taps=5, step_size=0.1, keep_history=True)
    assert out.cleaned.shape == d.shape and out.weights.shape == (5,)
    assert out.weight_history.shape == (len(d), 5)
    np.testing.assert_allclose(out.cleaned + out.interference, d)
    np.testing.assert_array_equal(d, rec.measured)
    np.testing.assert_array_equal(r, rec.reference)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(step_size=0.0),
        dict(step_size=2.0),
        dict(step_size=0.5, delta=-1.0),
        dict(step_size=0.5, normaliser="fixed"),
        dict(step_size=0.5, normaliser="other"),
    ],
)
def test_invalid_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        nlms_filter([1.0, 2.0], [1.0, 2.0], num_taps=1, **kwargs)
