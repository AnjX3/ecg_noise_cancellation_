"""Checks for the experiment protocol (src/experiment.py) and the runner."""

import csv
import json

import numpy as np
import pytest

from run_experiments import main
from src.experiment import load_config, summarise, tap_energy


def test_tap_energy_matches_direct_sum():
    r = np.array([1.0, 2.0, 3.0, 4.0])
    # M=2: ||x[n]||^2 = r[n]^2 + r[n-1]^2 -> [1, 5, 13, 25]
    np.testing.assert_allclose(tap_energy(r, 2), [1, 5, 13, 25])


def test_overlapping_seeds_are_rejected(tmp_path):
    cfg = json.loads(open("configs/smoke.json").read())
    cfg["test_seeds"] = cfg["validation_seeds"]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(cfg))
    with pytest.raises(ValueError):
        load_config(path)


def test_summarise_paired_difference():
    rows = []
    for seed, (lms, nlms, abl) in enumerate([(1.0, 2.0, 1.5), (2.0, 4.0, 2.0)]):
        for method, value in (("lms", lms), ("nlms", nlms), ("ablation", abl)):
            rows.append({"condition": "c", "seed": seed, "method": method,
                         "snr_improvement_db": value})
    s = {x["contrast"]: x for x in summarise(rows)}
    assert s["nlms - lms"]["mean_diff"] == pytest.approx(1.5)  # diffs [1, 2]
    assert s["nlms - lms"]["wins"] == 2
    assert s["nlms - ablation"]["mean_diff"] == pytest.approx(1.25)  # diffs [0.5, 2]


def test_smoke_run_creates_all_outputs(tmp_path):
    out = main(["--config", "configs/smoke.json", "--output", str(tmp_path / "smoke")])
    for name in ("params.json", "tuning.csv", "results.csv", "summary.csv", "curves.csv"):
        assert (out / name).exists()
    for name in ("comparison.png", "learning_curves.png", "example_scale_1.png"):
        assert (out / "figures" / name).exists()

    rows = list(csv.DictReader(open(out / "results.csv")))
    cfg = load_config("configs/smoke.json")
    n_seeds = cfg["test_seeds"][1] - cfg["test_seeds"][0]
    assert len(rows) == len(cfg["conditions"]) * n_seeds * 4  # input + 3 methods
    test_seeds = set(range(*cfg["test_seeds"]))
    assert {int(r["seed"]) for r in rows} == test_seeds
    # The unfiltered input has zero improvement by definition.
    assert all(float(r["snr_improvement_db"]) == 0 for r in rows if r["method"] == "input")
