"""Checks for the synthetic data generator (src/data.py)."""

import numpy as np
import pytest

from src.data import PATHWAY, SPLITS, make_recording


def guide_make_ecg(seed, seconds=12, fs=250, scale=1.0):
    """Verbatim copy of the course guide's generator, used as a reference."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * fs)) / fs
    clean = np.zeros_like(t)
    interval = rng.uniform(0.75, 1.05)
    pulses = [(0.12, -0.18, 0.035), (-0.15, -0.035, 0.012), (1.0, 0.0, 0.016),
              (-0.25, 0.035, 0.014), (0.30, 0.24, 0.065)]
    for beat in np.arange(0.6, seconds - 0.4, interval):
        for amplitude, offset, width in pulses:
            clean += amplitude * np.exp(-0.5 * ((t - beat - offset) / width) ** 2)
    phase = rng.uniform(0, 2 * np.pi)
    reference = scale * (np.sin(2 * np.pi * 50 * t + phase) + 0.2 * rng.normal(size=len(t)))
    pathway = np.array([0.35, -0.15, 0.08])
    interference = np.convolve(reference, pathway, mode="full")[: len(t)]
    measured = clean + interference
    measured += 0.02 * rng.normal(size=len(t))
    return clean, measured, reference


@pytest.mark.parametrize("seed,scale", [(0, 1.0), (7, 0.3), (1000, 3.0)])
def test_default_matches_course_guide(seed, scale):
    rec = make_recording(seed, scale=scale)
    clean, measured, reference = guide_make_ecg(seed, scale=scale)
    np.testing.assert_array_equal(rec.clean, clean)
    np.testing.assert_array_equal(rec.measured, measured)
    np.testing.assert_array_equal(rec.reference, reference)


def test_shapes_finite_and_reproducible():
    a, b = make_recording(3, seconds=4), make_recording(3, seconds=4)
    for x in (a.clean, a.measured, a.reference):
        assert x.shape == (4 * 250,)
        assert np.all(np.isfinite(x))
    np.testing.assert_array_equal(a.measured, b.measured)
    assert not np.array_equal(a.measured, make_recording(4, seconds=4).measured)


def test_leakage_changes_only_the_reference():
    base = make_recording(5)
    leaky = make_recording(5, leakage=0.2)
    np.testing.assert_array_equal(leaky.measured, base.measured)
    np.testing.assert_allclose(leaky.reference, base.reference + 0.2 * base.clean)


def test_pathway_change_only_affects_later_samples():
    base = make_recording(6)
    changed = make_recording(6, pathway_change_at=6.0)
    k = 6 * 250
    np.testing.assert_array_equal(changed.measured[:k], base.measured[:k])
    assert not np.allclose(changed.measured[k:], base.measured[k:])


def test_interference_is_reference_through_pathway():
    rec = make_recording(8)
    # Remove the clean ECG; what remains is pathway * reference + 0.02 sensor noise.
    residual = rec.measured - rec.clean - np.convolve(rec.reference, PATHWAY)[: len(rec.clean)]
    assert residual.std() == pytest.approx(0.02, rel=0.1)


def test_splits_are_disjoint():
    dev, val, test = (set(SPLITS[k]) for k in ("dev", "val", "test"))
    assert not (dev & val or dev & test or val & test)
    assert len(test) >= 20


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        make_recording(0, seconds=0)
    with pytest.raises(ValueError):
        make_recording(0, scale=-1)
