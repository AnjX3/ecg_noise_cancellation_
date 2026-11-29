# Adaptive ECG noise cancellation: LMS vs normalised LMS

EEP55C36 Computational Methods and Algorithms, final project, **Track B (Biomedical)**.

This project reproduces the reference-noise cancellation idea from
N. V. Thakor and Y.-S. Zhu (1991), "Applications of Adaptive Filtering to ECG
Analysis: Noise Cancellation and Arrhythmia Detection", *IEEE Trans. Biomedical
Engineering* 38(8), 785–794, [doi:10.1109/10.83591](https://doi.org/10.1109/10.83591).
Arrhythmia detection is outside the scope.

* **Baseline:** least-mean-squares (LMS) adaptive filter, [src/baseline.py](src/baseline.py).
* **Change:** normalised LMS (NLMS), which divides the step size by the
  reference-tap energy, [src/modified.py](src/modified.py). NLMS is a known method
  (Nagumo & Noda, 1967), implemented here independently.
* **Hypothesis:** with settings tuned at one reference scale, NLMS keeps working
  when the reference scale changes, whereas the best LMS step depends on it.
* **Main finding:** tuned at scale 1, NLMS and LMS are within 0.2 dB at scale 1,
  NLMS is **13.6 dB better** at scale 3 (LMS becomes erratic), and **0.6 dB worse**
  at scale 0.3 (NLMS adapts faster but fluctuates more). See [Results](#results).

All signals are **synthetic** ECG-like waveforms ([src/data.py](src/data.py)).
No clinical claims are made.

## Repository layout

| Path | Contents |
|---|---|
| [src/data.py](src/data.py) | Synthetic recordings, seed splits, stress options (leakage, pathway change) |
| [src/metrics.py](src/metrics.py) | MSE, SNR, SNR improvement, paired 95% confidence interval |
| [src/baseline.py](src/baseline.py) | LMS baseline (unchanged since the baseline commit) |
| [src/modified.py](src/modified.py) | NLMS modification and the fixed-normaliser ablation |
| [src/experiment.py](src/experiment.py) | Tuning on validation data, paired test runs, summaries |
| [src/figures.py](src/figures.py) | Figures generated from the saved CSV files |
| [run_experiments.py](run_experiments.py) | One command: data → tuning → methods → CSVs → figures |
| [configs/](configs/) | `smoke.json` (quick check) and `final.json` (reported results) |
| [results/](results/) | Final CSVs, `params.json` and [figures](results/figures/) |
| [tests/](tests/) | Hand-computed examples, edge cases, properties, end-to-end smoke run |
| [report/](report/) | Report source (`report.md`), build script and `report.pdf` |
| [docs/progress.md](docs/progress.md) | Development log and decisions |
| [docs/ai_usage.md](docs/ai_usage.md) | Declaration of AI assistance |

## Setup

Tested on macOS 27.2 (Apple M4) with Python 3.13.5 and the exact versions in
[requirements.txt](requirements.txt).

Option A: conda

```bash
git clone https://github.com/AnjX3/ecg_noise_cancellation_.git
cd ecg_noise_cancellation_
conda create -n ecg-anc python=3.13 -y
conda activate ecg-anc
pip install -r requirements.txt
```

Option B: venv

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

All commands are run from the repository root.

| Command | What it does | Time (M4) |
|---|---|---|
| `python -m pytest` | 45 checks; expect `45 passed` | ~2 s |
| `python run_experiments.py --config configs/smoke.json` | Small run of both methods, writes `results/smoke/` | ~2 s |
| `python run_experiments.py --config configs/final.json` | Full results in `results/` | ~7 s |

Each run creates its output folder and writes:

| File | Contents |
|---|---|
| `params.json` | Frozen settings chosen on validation data, config, software and platform |
| `tuning.csv` | Every validation trial (method, M, step, mean SNR improvement) |
| `results.csv` | One row per condition × test seed × method: SNR in/out, SNR improvement, early (first-second) improvement, MSE, R-peak error, runtime |
| `summary.csv` | Paired NLMS − LMS and NLMS − ablation differences, mean and 95% CI |
| `curves.csv` | Mean squared error over time (0.1 s blocks) per condition and method |
| `figures/*.png` | Comparison, learning curves and example signals |

All numbers are deterministic except runtimes, which vary between runs and machines.

## Method

At sample n, with measured ECG d[n], reference r[n] and filter length M:

| Symbol | Meaning |
|---|---|
| x[n] = [r[n], …, r[n−M+1]] | most recent M reference samples (zeros before the start) |
| y[n] = wᵀx[n] | predicted interference |
| e[n] = d[n] − y[n] | **cleaned ECG** (output) |
| LMS | w ← w + μ e[n] x[n] |
| NLMS | w ← w + μ̃ / (δ + ‖x[n]‖²) · e[n] x[n], 0 < μ̃ < 2, δ = 10⁻⁶ |
| Ablation | NLMS with ‖x[n]‖² replaced by one constant (mean validation tap energy) |

Weights start at zero and are reset for every recording.

## Experimental protocol

* **Data:** the course guide's generator (12 s, 250 Hz). Interference is the
  reference (50 Hz hum + white noise) passed through an unknown 3-tap pathway.
* **Splits (whole recordings):** development seeds 0–19 (debugging),
  validation 100–109 (tuning), test 1000–1019 (final results). Configs store
  seeds as `[start, stop)`.
* **Tuning:** at reference scale 1 only, equal budget per method:
  M ∈ {4, 8, 16} × 7 step sizes. Criterion: mean SNR improvement on validation.
  Frozen choice: LMS M = 4, μ = 0.05; NLMS M = 4, μ̃ = 0.1 (both inside their grids).
* **Test conditions (20 paired recordings each):** reference scale 0.3, 1 and 3;
  stress cases: pathway changes at 6 s; ECG leakage into the reference (r ← r + 0.2 s).
* **Primary metric (chosen in advance):** SNR improvement in dB after a 1 s warm-up,
  larger is better. Secondary: first-second improvement (adaptation), MSE,
  mean absolute error at R-peaks (distortion), runtime.
* **Uncertainty:** paired per-recording differences, mean with a Student-t 95%
  confidence interval over the 20 independent recordings.
* **Runtime:** median of 3 runs per recording after a warm-up call; filtering
  only (excludes data generation and tuning).

## Results

Paired SNR-improvement difference, **NLMS − LMS** (dB, positive = NLMS better):

| Condition | Mean [95% CI] | NLMS better in |
|---|---|---|
| scale 0.3 | −0.60 [−0.80, −0.40] | 0/20 |
| scale 1 (tuning scale) | +0.17 [+0.06, +0.29] | 18/20 |
| scale 3 | **+13.56 [+13.15, +13.97]** | 20/20 |
| pathway change | +0.06 [−0.02, +0.13] | 14/20 |
| leakage 0.2 | +0.23 [+0.10, +0.36] | 15/20 |

* **Ablation:** with the live normalisation switched off, the scale-3 gain mostly
  disappears (NLMS − ablation +12.4 dB), so the gain comes from the sample-by-sample
  normalisation, not just a different step size.
* **Adaptation:** in the first second NLMS improves SNR by 6.1 dB at scale 0.3
  versus 2.9 dB for LMS, but its steady-state error is slightly higher.
* **Distortion:** at scale 3, R-peak error falls from 0.58 (LMS) to 0.05 (NLMS).
  At scale 0.3, NLMS has higher R-peak error (0.047 vs 0.021).
* **Runtime:** 3.8 ms (LMS) vs 5.1 ms (NLMS) per 12 s recording, about 35% more,
  from one extra length-M dot product per sample.
* **Leakage:** both methods remove part of the ECG when it leaks into the
  reference; error grows over time (see learning curves). NLMS does not fix this.

![comparison](results/figures/comparison.png)
![learning curves](results/figures/learning_curves.png)

Example outputs: [scale 1](results/figures/example_scale_1.png),
[scale 3](results/figures/example_scale_3.png),
[leakage](results/figures/example_leakage_0.2.png).

## Limitations

* Synthetic signals only; the ECG model is a sum of pulses, not physiology.
* Uncorrelated is assumed between ECG and reference; leakage breaks this and
  both methods then distort the ECG.
* Settings were tuned at one scale on purpose to test robustness; re-tuning LMS
  for each scale would remove most of its scale-3 loss.
* The smallest filter length tried was M = 4 (the true pathway has 3 taps).
* Runtimes are for a pure-Python loop on one machine.

## Citations

* N. V. Thakor and Y.-S. Zhu, IEEE TBME 38(8), 1991, doi:10.1109/10.83591.
* J. Nagumo and A. Noda, "A learning method for system identification",
  IEEE Trans. Automatic Control 12(3), 1967.
* S. Haykin, *Adaptive Filter Theory*, Prentice Hall.
* The data generator follows the course mathematical guide (Track B).

## AI assistance

See [docs/ai_usage.md](docs/ai_usage.md).
