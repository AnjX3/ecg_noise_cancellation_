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

All signals are **synthetic** ECG-like waveforms ([src/data.py](src/data.py)).
No clinical claims are made.

> Status: baseline, modification, data generator, metrics and tests are done.
> Experiments, figures and the report are in progress.

## Repository layout

| Path | Contents |
|---|---|
| [src/data.py](src/data.py) | Synthetic recordings, seeds for dev/validation/test splits, stress options |
| [src/metrics.py](src/metrics.py) | MSE, SNR, SNR improvement, paired 95% confidence interval |
| [src/baseline.py](src/baseline.py) | LMS baseline (unchanged after the baseline commit) |
| [src/modified.py](src/modified.py) | NLMS modification and the fixed-normaliser ablation |
| [tests/](tests/) | Hand-computed examples, edge cases and property checks |
| [docs/progress.md](docs/progress.md) | Development log and decisions |
| [docs/ai_usage.md](docs/ai_usage.md) | Declaration of AI assistance |

## Setup (tested on macOS 27.2, Apple M4, Python 3.13.5)

Option A: conda

```bash
git clone <REPOSITORY_URL>
cd ecg-noise-cancellation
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

## Run the checks

```bash
python -m pytest
```

Expected: all tests pass in about one second.

## Method summary

At sample n, with measured ECG d[n], reference r[n] and filter length M:

| Symbol | Meaning |
|---|---|
| x[n] = [r[n], …, r[n−M+1]] | most recent M reference samples (zeros before the start) |
| y[n] = wᵀx[n] | predicted interference |
| e[n] = d[n] − y[n] | **cleaned ECG** (output) |
| LMS | w ← w + μ e[n] x[n] |
| NLMS | w ← w + μ̃ / (δ + ‖x[n]‖²) · e[n] x[n], 0 < μ̃ < 2 |

## Citations

* N. V. Thakor and Y.-S. Zhu, IEEE TBME 38(8), 1991, doi:10.1109/10.83591.
* J. Nagumo and A. Noda, "A learning method for system identification",
  IEEE Trans. Automatic Control 12(3), 1967.
* S. Haykin, *Adaptive Filter Theory*, Prentice Hall.
* The data generator follows the course mathematical guide (Track B).

## AI assistance

See [docs/ai_usage.md](docs/ai_usage.md).
