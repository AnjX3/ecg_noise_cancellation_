# Progress log

## 28 Nov 2026

**Decisions**
* Chose Track B (ECG noise cancellation, Thakor & Zhu 1991).
* Change: normalised LMS (NLMS). Hypothesis: invariance to reference scale.
* Seeds: development 0–19, validation 100–109, test 1000–1019 (whole recordings).
* Warm-up of 1 s (250 samples) excluded from metrics.
* Primary metric (fixed in advance): SNR improvement in dB, larger is better,
  reported as paired NLMS − LMS difference per test recording with a 95% t-interval.
* Ablation: NLMS code with a fixed normaliser (equivalent to LMS with a rescaled step).

**Done**
* Repository skeleton, pinned dependencies, conda instructions.
* `src/data.py`: generator matches the course guide exactly (tested), plus
  leakage and pathway-change stress options.
* `src/metrics.py`: MSE, SNR, SNR improvement, paired confidence interval.
* `src/baseline.py`: LMS, verified with the guide's hand example and a 2-tap example.
* `src/modified.py`: NLMS, verified by hand examples, exact scale invariance
  (δ = 0) and equality of the ablation with LMS.

**Observation (development seeds 0–4, untuned settings, not a result)**
LMS μ = 0.01 vs NLMS μ̃ = 0.02, M = 8, mean SNR improvement:
scale 0.3: 6.2 vs 7.6 dB; scale 1: 12.4 vs 10.7 dB; scale 3: 19.1 vs 11.2 dB.
At large scales LMS with a small μ is still stable and adapts faster, so NLMS
may not win everywhere. Settings must be tuned on validation data before any conclusion.

**Next**
* `run_experiments.py` with smoke and final configs, CSV output.
* Tune M, μ, μ̃ on validation data at scale 1, then freeze.
* Figures, stress cases, ablation, runtime.
