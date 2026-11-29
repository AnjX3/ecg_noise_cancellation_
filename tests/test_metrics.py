"""Checks for the evaluation metrics (src/metrics.py), using hand-computed values."""

import math

import numpy as np
import pytest

from src.metrics import mse, paired_mean_ci, snr_db, snr_improvement_db


def test_mse_hand_example():
    # errors are [1, -1, 0, 2] -> squares [1, 1, 0, 4] -> mean 1.5
    assert mse([2, 1, 3, 6], [1, 2, 3, 4]) == pytest.approx(1.5)


def test_mse_respects_warmup():
    # only the last two samples are evaluated: errors [0, 2] -> mean 2
    assert mse([2, 1, 3, 6], [1, 2, 3, 4], start=2) == pytest.approx(2.0)


def test_snr_hand_example():
    clean = np.array([1.0, -1.0, 1.0, -1.0])  # signal energy 4
    estimate = clean + np.array([0.1, -0.1, 0.1, -0.1])  # error energy 0.04
    assert snr_db(estimate, clean) == pytest.approx(20.0)  # 10 log10(100)


def test_snr_exact_estimate_is_infinite():
    assert math.isinf(snr_db([1.0, 2.0], [1.0, 2.0]))


def test_snr_improvement():
    clean = np.array([1.0, -1.0, 1.0, -1.0])
    measured = clean + 1.0  # error energy 4 -> 0 dB
    estimate = clean + 0.1  # error energy 0.04 -> 20 dB
    assert snr_improvement_db(estimate, measured, clean) == pytest.approx(20.0)


def test_paired_ci_constant_differences_has_zero_width():
    assert paired_mean_ci([2.0] * 20) == pytest.approx((2.0, 2.0, 2.0))


def test_paired_ci_known_value():
    # mean 2, sample sd 1, n 4 -> half-width t_{0.975,3} * 1/2 = 3.182446 / 2
    mean, lo, hi = paired_mean_ci([1.0, 2.0, 3.0, 2.0])
    sd = np.std([1, 2, 3, 2], ddof=1)
    half = 3.182446305 * sd / 2
    assert (mean, lo, hi) == pytest.approx((2.0, 2.0 - half, 2.0 + half), rel=1e-6)


def test_inputs_not_mutated_and_bad_inputs_raise():
    est, ref = np.array([1.0, 2.0]), np.array([1.0, 1.0])
    mse(est, ref)
    assert est.tolist() == [1.0, 2.0] and ref.tolist() == [1.0, 1.0]
    with pytest.raises(ValueError):
        mse([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_mean_ci([])
