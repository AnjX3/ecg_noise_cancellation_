"""Experiment protocol: tuning on validation data, then a paired test comparison.

Protocol (all settings come from a JSON config, see ``configs/``):

1. **Tuning** uses only the validation seeds at the tuning scale (1.0). Each
   method gets the same budget: every filter length M in ``num_taps`` combined
   with every step size in its own step grid. The setting with the highest mean
   SNR improvement (after warm-up) is frozen.
2. **Ablation** uses NLMS's frozen M and step, but replaces the live tap energy
   with one constant: the mean ||x[n]||^2 over the validation recordings. That
   constant is computed from the reference signal only (no clean ECG).
3. **Testing** runs every method on the same test recordings for each condition
   (reference scale 0.3/1/3, pathway change, leakage). Weights reset for every
   recording. The clean ECG is used only to score results.

Methods: ``input`` (no filtering, e = d), ``lms``, ``nlms``, ``ablation``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from src.baseline import FilterResult, lms_filter
from src.data import Recording, make_recording
from src.metrics import mse, paired_mean_ci, snr_db
from src.modified import nlms_filter

METHODS = ("lms", "nlms", "ablation")


def load_config(path: str | Path) -> dict:
    """Read a JSON experiment config and check that validation and test seeds differ."""
    config = json.loads(Path(path).read_text())
    if set(seed_range(config, "validation_seeds")) & set(seed_range(config, "test_seeds")):
        raise ValueError("validation and test seeds must not overlap")
    return config


def seed_range(config: dict, key: str) -> range:
    """Seeds are stored as [start, stop) pairs, e.g. [1000, 1020] -> 1000..1019."""
    start, stop = config[key]
    return range(start, stop)


def recording(config: dict, seed: int, condition: dict) -> Recording:
    """Generate the recording for one seed under one test condition."""
    return make_recording(
        seed,
        seconds=config["seconds"],
        fs=config["fs"],
        scale=condition.get("scale", 1.0),
        leakage=condition.get("leakage", 0.0),
        pathway_change_at=condition.get("pathway_change_at"),
    )


def run_method(method: str, rec: Recording, params: dict, delta: float) -> FilterResult:
    """Apply one method to a recording with frozen parameters."""
    p = params[method]
    if method == "lms":
        return lms_filter(rec.measured, rec.reference, p["num_taps"], p["step_size"])
    if method == "nlms":
        return nlms_filter(rec.measured, rec.reference, p["num_taps"], p["step_size"], delta)
    if method == "ablation":
        return nlms_filter(rec.measured, rec.reference, p["num_taps"], p["step_size"], delta,
                           normaliser="fixed", fixed_energy=p["fixed_energy"])
    raise ValueError(f"unknown method {method!r}")


def r_peak_error(estimate: np.ndarray, clean: np.ndarray, start: int) -> float:
    """Mean absolute error at the R-peaks of the clean ECG (after warm-up).

    Measures distortion of the most important ECG feature. R-peaks are the
    clean-signal maxima above 0.6 (the R pulse has amplitude 1).
    """
    peaks, _ = find_peaks(clean, height=0.6)
    peaks = peaks[peaks >= start]
    if peaks.size == 0:
        return float("nan")
    return float(np.mean(np.abs(estimate[peaks] - clean[peaks])))


def evaluate(estimate: np.ndarray, rec: Recording, warmup: int) -> dict:
    """Score one estimate. ``early`` = first second (adaptation), others after warm-up."""
    snr_in = snr_db(rec.measured, rec.clean, warmup)
    snr_out = snr_db(estimate, rec.clean, warmup)
    early_in = snr_db(rec.measured[:warmup], rec.clean[:warmup])
    early_out = snr_db(estimate[:warmup], rec.clean[:warmup])
    return {
        "snr_in_db": snr_in,
        "snr_out_db": snr_out,
        "snr_improvement_db": snr_out - snr_in,
        "early_improvement_db": early_out - early_in,
        "mse": mse(estimate, rec.clean, warmup),
        "r_peak_error": r_peak_error(estimate, rec.clean, warmup),
    }


def tap_energy(reference: np.ndarray, num_taps: int) -> np.ndarray:
    """||x[n]||^2 for every n, where x[n] holds the last M reference samples."""
    return np.convolve(reference**2, np.ones(num_taps))[: len(reference)]


def tune(config: dict) -> tuple[dict, list[dict]]:
    """Grid-search each method on validation data; return frozen params and all trials."""
    grid = config["tuning"]
    condition = {"scale": grid["scale"]}
    warmup = int(config["warmup_seconds"] * config["fs"])
    recs = [recording(config, s, condition) for s in seed_range(config, "validation_seeds")]
    delta = config["delta"]

    trials, params = [], {}
    for method, steps in (("lms", grid["lms_steps"]), ("nlms", grid["nlms_steps"])):
        best = None
        for m in grid["num_taps"]:
            for step in steps:
                trial_params = {method: {"num_taps": m, "step_size": step}}
                with np.errstate(over="ignore", invalid="ignore"):
                    scores = [
                        evaluate(run_method(method, r, trial_params, delta).cleaned, r, warmup)
                        ["snr_improvement_db"]
                        for r in recs
                    ]
                score = float(np.mean(scores)) if np.all(np.isfinite(scores)) else -np.inf
                trials.append({"method": method, "num_taps": m, "step_size": step,
                               "mean_val_snr_improvement_db": score})
                if best is None or score > best[0]:
                    best = (score, m, step)
        params[method] = {"num_taps": best[1], "step_size": best[2],
                          "val_snr_improvement_db": best[0]}

    m = params["nlms"]["num_taps"]
    energy = float(np.mean([tap_energy(r.reference, m).mean() for r in recs]))
    params["ablation"] = {"num_taps": m, "step_size": params["nlms"]["step_size"],
                          "fixed_energy": energy}
    return params, trials


def timed_run(method: str, rec: Recording, params: dict, delta: float, repeats: int):
    """Run a method ``repeats`` times; return its result and the median runtime in s."""
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = run_method(method, rec, params, delta)
        times.append(time.perf_counter() - start)
    return result, float(np.median(times))


def learning_curve(estimate: np.ndarray, clean: np.ndarray, block: int) -> np.ndarray:
    """Squared error (estimate - clean)^2 averaged over consecutive blocks of samples."""
    err = (estimate - clean) ** 2
    usable = len(err) // block * block
    return err[:usable].reshape(-1, block).mean(axis=1)


def run_tests(config: dict, params: dict) -> tuple[list[dict], list[dict]]:
    """Run all methods on all test recordings for every condition.

    Returns:
        rows: one dict per (condition, seed, method) with metrics and runtime.
        curves: mean learning curve per (condition, method), 0.1 s blocks.
    """
    fs, delta = config["fs"], config["delta"]
    warmup = int(config["warmup_seconds"] * fs)
    block = max(1, fs // 10)
    repeats = config["timing_repeats"]

    # Warm-up call so first-run overheads are not timed.
    warm = recording(config, 0, {"scale": 1.0})
    for method in METHODS:
        run_method(method, warm, params, delta)

    rows, curves = [], []
    for cond in config["conditions"]:
        sums: dict[str, np.ndarray] = {}
        seeds = seed_range(config, "test_seeds")
        for seed in seeds:
            rec = recording(config, seed, cond)
            outputs = {"input": (rec.measured, 0.0)}
            for method in METHODS:
                with np.errstate(over="ignore", invalid="ignore"):
                    result, runtime = timed_run(method, rec, params, delta, repeats)
                outputs[method] = (result.cleaned, runtime)
            for method, (estimate, runtime) in outputs.items():
                rows.append({"condition": cond["name"], "seed": seed, "method": method,
                             **evaluate(estimate, rec, warmup), "runtime_s": runtime})
                curve = learning_curve(estimate, rec.clean, block)
                sums[method] = sums.get(method, 0) + curve
        for method, total in sums.items():
            for i, value in enumerate(total / len(seeds)):
                curves.append({"condition": cond["name"], "method": method,
                               "time_s": (i + 0.5) * block / fs, "mean_squared_error": value})
    return rows, curves


def summarise(rows: list[dict], metric: str = "snr_improvement_db") -> list[dict]:
    """Paired per-recording differences with 95% CIs, for each condition.

    Contrasts: nlms - lms (the main question) and nlms - ablation (does the
    live normalisation matter, all else fixed). ``wins`` counts recordings where
    NLMS is better: a positive difference for SNR metrics (larger is better), a
    negative one for error metrics such as ``mse`` and ``r_peak_error``.
    """
    larger_is_better = metric.endswith("_db")
    table = {(r["condition"], r["seed"], r["method"]): r[metric] for r in rows}
    conditions = list(dict.fromkeys(r["condition"] for r in rows))
    out = []
    for cond in conditions:
        seeds = sorted({r["seed"] for r in rows if r["condition"] == cond})
        for a, b in (("nlms", "lms"), ("nlms", "ablation")):
            diffs = np.array([table[(cond, s, a)] - table[(cond, s, b)] for s in seeds])
            finite = diffs[np.isfinite(diffs)]
            mean, lo, hi = paired_mean_ci(finite) if finite.size else (np.nan,) * 3
            out.append({"condition": cond, "contrast": f"{a} - {b}", "metric": metric,
                        "n_pairs": int(finite.size), "n_nonfinite": int(diffs.size - finite.size),
                        "mean_diff": mean, "ci95_low": lo, "ci95_high": hi,
                        "wins": int(np.sum(finite > 0 if larger_is_better else finite < 0))})
    return out
