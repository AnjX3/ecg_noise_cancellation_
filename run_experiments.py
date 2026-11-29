"""Run the full pipeline: data -> tuning -> LMS/NLMS/ablation -> CSVs -> figures.

Usage:
    python run_experiments.py --config configs/smoke.json   # ~10 s check
    python run_experiments.py --config configs/final.json   # full results

Outputs (directory set by ``output_dir`` in the config, created if missing):
    params.json   frozen settings chosen on validation data, plus run info
    tuning.csv    every validation trial
    results.csv   one row per (condition, test seed, method)
    summary.csv   paired NLMS-LMS and NLMS-ablation differences with 95% CIs
    curves.csv    mean learning curves (squared error over time)
    figures/*.png figures generated from the CSV files above
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from src.experiment import load_config, run_tests, summarise, tune
from src.figures import make_figures


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write a list of dicts with identical keys to ``path``."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="path to a JSON config")
    parser.add_argument("--output", help="override the config's output_dir")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    out = Path(args.output or config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    print(f"[{config['name']}] tuning on validation seeds ...")
    params, trials = tune(config)
    for method, p in params.items():
        print(f"  {method:9s} {p}")

    print(f"[{config['name']}] running test conditions ...")
    rows, curves = run_tests(config, params)
    summary = summarise(rows) + summarise(rows, "r_peak_error")

    info = {
        "config": config,
        "params": params,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "runtime_note": "median of timing_repeats runs per recording, after a warm-up call; "
                        "excludes data generation and tuning",
    }
    (out / "params.json").write_text(json.dumps(info, indent=2))
    write_csv(out / "tuning.csv", trials)
    write_csv(out / "results.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "curves.csv", curves)
    make_figures(out)

    print(f"[{config['name']}] SNR improvement, NLMS - LMS (dB, mean [95% CI], NLMS wins):")
    for s in summary:
        if s["metric"] == "snr_improvement_db":
            print(f"  {s['condition']:15s} {s['contrast']:16s} {s['mean_diff']:+6.2f} "
                  f"[{s['ci95_low']:+6.2f}, {s['ci95_high']:+6.2f}]  {s['wins']}/{s['n_pairs']}")
    print(f"done in {time.perf_counter() - started:.1f} s; outputs in {out}/")
    return out


if __name__ == "__main__":
    main()
