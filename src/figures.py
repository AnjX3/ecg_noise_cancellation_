"""Figures generated only from the saved CSV/JSON outputs of run_experiments.py.

The example-signal figure re-runs the frozen filters on one test recording; the
recording and settings are fully determined by params.json, so it is reproducible.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOURS = {"input": "#9a9a9a", "lms": "#1f6fb4", "nlms": "#d9661f", "ablation": "#3a9a5b"}
LABELS = {"input": "unfiltered input", "lms": "LMS (baseline)", "nlms": "NLMS (modified)",
          "ablation": "ablation (fixed normaliser)"}


def _read(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def comparison_figure(out: Path) -> None:
    """Per-condition SNR improvement (all recordings) and paired NLMS-LMS difference."""
    rows = _read(out / "results.csv")
    summary = [s for s in _read(out / "summary.csv") if s["metric"] == "snr_improvement_db"]
    conditions = list(dict.fromkeys(r["condition"] for r in rows))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    width = 0.27
    for k, method in enumerate(("lms", "nlms", "ablation")):
        data = [[float(r["snr_improvement_db"]) for r in rows
                 if r["condition"] == c and r["method"] == method] for c in conditions]
        data = [[v for v in d if np.isfinite(v)] or [np.nan] for d in data]
        pos = np.arange(len(conditions)) + (k - 1) * width
        bp = ax1.boxplot(data, positions=pos, widths=width * 0.9, patch_artist=True,
                         showfliers=True, flierprops={"markersize": 3})
        for patch in bp["boxes"]:
            patch.set_facecolor(COLOURS[method])
            patch.set_alpha(0.75)
        ax1.plot([], [], "s", color=COLOURS[method], label=LABELS[method])
    ax1.set_xticks(range(len(conditions)), conditions, rotation=20)
    ax1.set_ylabel("SNR improvement after warm-up (dB)")
    ax1.set_title("Per-recording SNR improvement (larger is better)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    for k, contrast in enumerate(("nlms - lms", "nlms - ablation")):
        s = [x for x in summary if x["contrast"] == contrast]
        mean = np.array([float(x["mean_diff"]) for x in s])
        lo = np.array([float(x["ci95_low"]) for x in s])
        hi = np.array([float(x["ci95_high"]) for x in s])
        pos = np.arange(len(s)) + (k - 0.5) * 0.3
        ax2.errorbar(pos, mean, yerr=[mean - lo, hi - mean], fmt="o", capsize=4,
                     color=COLOURS["lms" if k == 0 else "ablation"], label=contrast.upper())
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xticks(range(len(conditions)), conditions, rotation=20)
    ax2.set_ylabel("paired difference (dB)")
    ax2.set_title("Mean paired difference with 95% CI\n(> 0 means NLMS is better)")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "figures" / "comparison.png", dpi=150)
    plt.close(fig)


def learning_curves_figure(out: Path) -> None:
    """Mean squared error over time for each condition (shows adaptation and tracking)."""
    curves = _read(out / "curves.csv")
    conditions = list(dict.fromkeys(c["condition"] for c in curves))
    fig, axes = plt.subplots(1, len(conditions), figsize=(3.2 * len(conditions), 3.4),
                             sharey=True)
    for ax, cond in zip(np.atleast_1d(axes), conditions):
        for method in ("input", "lms", "nlms", "ablation"):
            pts = [c for c in curves if c["condition"] == cond and c["method"] == method]
            t = [float(p["time_s"]) for p in pts]
            y = [float(p["mean_squared_error"]) for p in pts]
            ax.semilogy(t, y, color=COLOURS[method], label=LABELS[method], lw=1.2)
        ax.set_title(cond)
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("mean squared error (log scale)")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.suptitle("Learning curves: error vs time, averaged over test recordings (0.1 s blocks)")
    fig.tight_layout()
    fig.savefig(out / "figures" / "learning_curves.png", dpi=150)
    plt.close(fig)


def example_figure(out: Path, condition_name: str = "scale_1", seconds: float = 3.0) -> None:
    """One test recording: clean, measured and both filter outputs."""
    from src.experiment import recording, run_method  # local import avoids a cycle

    info = json.loads((out / "params.json").read_text())
    config, params = info["config"], info["params"]
    cond = next(c for c in config["conditions"] if c["name"] == condition_name)
    seed = config["test_seeds"][0]
    rec = recording(config, seed, cond)
    n = int(seconds * rec.fs)
    t = np.arange(n) / rec.fs

    fig, axes = plt.subplots(3, 1, figsize=(10, 6), sharex=True)
    panels = [("input", rec.measured)] + [
        (m, run_method(m, rec, params, config["delta"]).cleaned) for m in ("lms", "nlms")
    ]
    for ax, (method, sig) in zip(axes, panels):
        ax.plot(t, sig[:n], color=COLOURS[method], lw=1, label=LABELS[method])
        ax.plot(t, rec.clean[:n], "k--", lw=0.8, label="true clean ECG")
        ax.axvline(config["warmup_seconds"], color="red", lw=0.6, ls=":")
        ax.set_ylabel("amplitude")
        ax.legend(loc="upper right", fontsize=8)
    axes[-1].set_xlabel("time (s); red line = end of warm-up")
    fig.suptitle(f"Synthetic example: test seed {seed}, condition {condition_name}")
    fig.tight_layout()
    fig.savefig(out / "figures" / f"example_{condition_name}.png", dpi=150)
    plt.close(fig)


def make_figures(out: str | Path) -> None:
    """Create all figures in ``<out>/figures`` from the saved outputs in ``out``."""
    out = Path(out)
    (out / "figures").mkdir(exist_ok=True)
    comparison_figure(out)
    learning_curves_figure(out)
    example_figure(out, "scale_1")
    example_figure(out, "scale_3")
    example_figure(out, "leakage_0.2")
