---
title: "Adaptive ECG noise cancellation: LMS versus normalised LMS"
subtitle: "EEP55C36 Computational Methods and Algorithms — mini-project, Track B (Biomedical)"
author: "Anjali Harer · Code: <https://github.com/AnjX3/ecg_noise_cancellation_> (tag `v1.0-submission`)"
lang: en-GB
---

## 1 Problem and baseline

An electrocardiogram (ECG) electrode picks up the heart signal plus interference
(mains hum, other noise). A second *reference* sensor records the interference
source but not the heart. Thakor and Zhu [1] cancel the interference with an
adaptive filter that learns how the reference reaches the ECG electrode. At
sample $n$ (sampling rate $f_s = 250$ Hz) the signal model is

$$d[n] = s[n] + v[n] + \eta[n], \qquad v[n] = \sum_{k=0}^{2} p_k\, r[n-k],$$

where $d$ is the measured ECG, $s$ the clean ECG, $v$ the interference, $\eta$
white sensor noise (standard deviation 0.02), $r$ the reference, and $p_k$ the
unknown interference pathway, $p = (0.35, -0.15, 0.08)$. The reference is
$r[n] = a\,(\sin(2\pi\, 50\, n/f_s + \phi) + 0.2\,\xi[n])$ with amplitude
(scale) $a$, random phase $\phi$ and white Gaussian $\xi$. All signals are
synthetic (a sum of Gaussian P-QRS-T pulses, from the course guide), so no
clinical claim is made.

An FIR filter with $M$ weights $\mathbf w[n]\in\mathbb R^M$ sees the tap vector
$\mathbf x[n] = (r[n], r[n-1], \dots, r[n-M+1])^\top$ (zeros before the start),
predicts the interference $y[n] = \mathbf w[n]^\top \mathbf x[n]$ and outputs the
error $e[n] = d[n] - y[n]$, which **is the cleaned ECG**. Because $s$ is
uncorrelated with $r$, minimising $\mathbb E[e^2]$ removes only the part of $d$
that can be predicted from $r$. The **baseline** is the least-mean-squares (LMS)
update with step size $\mu>0$ and $\mathbf w[0]=\mathbf 0$:

$$\mathbf w[n+1] = \mathbf w[n] + \mu\, e[n]\, \mathbf x[n]. \qquad (1)$$

## 2 Change: normalised LMS (NLMS) and hypothesis

The LMS correction in (1) is proportional to $\mathbf x$ through $e$ and again
directly, so its size grows with $a^2$. Let $E = \mathbb E\|\mathbf x[n]\|^2 =
\operatorname{tr}\mathbf R$, where $\mathbf R = \mathbb E[\mathbf x\mathbf x^\top]$.
Standard approximations [3] give mean-square stability for roughly
$0<\mu<2/E$ and a steady-state *misadjustment* (excess error relative to the
error floor $J_{\min} = \mathbb E[(s+\eta)^2]$) of $\mathcal M_{\text{LMS}}
\approx \mu E/2$. Scaling the reference by $a$ multiplies $E$ by $a^2$, so the
best $\mu$ depends on the signal level, which is unknown in practice. The
**change** is NLMS [2, 3], which divides the step by the current tap energy:

$$\mathbf w[n+1] = \mathbf w[n] + \frac{\tilde\mu}{\delta + \|\mathbf x[n]\|^2}\, e[n]\, \mathbf x[n], \qquad 0<\tilde\mu<2,\ \delta = 10^{-6}. \qquad (2)$$

Here $\tilde\mu$ is the normalised step and $\delta$ a small constant that prevents
division by zero. With $\delta = 0$, replacing $r$ by $a r$ turns the weights into
$\mathbf w/a$ and leaves $e$ unchanged (tested in the code), and $\mathcal M_{\text{NLMS}} \approx
\tilde\mu/(2-\tilde\mu)$ does not depend on $a$ [3]. The cost is one extra
length-$M$ dot product per sample.

**Hypothesis (fixed before testing).** With settings tuned at one reference scale,
NLMS keeps its SNR improvement when the scale changes, whereas tuned LMS degrades.

**Ablation.** To check that any gain comes from the sample-by-sample normalisation
and not just from a different step, the ablation runs (2) with $\|\mathbf x[n]\|^2$
replaced by one constant $\bar E$, the mean tap energy over the validation
references. This is exactly LMS with $\mu = \tilde\mu/(\delta+\bar E)$.

## 3 Experimental protocol

* **Data and splits.** 12 s recordings; whole recordings are split by random seed:
  development 0–19 (debugging only), validation 100–109 (tuning), test 1000–1019
  (results). Weights are reset to zero for each recording.
* **Tuning (validation, scale $a=1$ only, equal budget).** Grid
  $M\in\{4,8,16\}$ × 7 steps per method ($\mu \in [0.002, 0.2]$,
  $\tilde\mu \in [0.02, 1.5]$); the best mean SNR improvement wins and is frozen:
  LMS $M=4,\ \mu = 0.05$; NLMS $M=4,\ \tilde\mu = 0.1$ (both inside their grids);
  ablation $\bar E = 2.165$.
* **Test conditions** (20 paired recordings each): scale $a \in \{0.3, 1, 3\}$;
  *pathway change*: $p$ switches to $(-0.30, 0.20, 0.10)$ at 6 s;
  *leakage*: $r \leftarrow r + 0.2\,s$, which breaks the uncorrelated assumption.
* **Primary metric (fixed in advance).** With warm-up $N_w = 250$ samples (1 s)
  excluded and $\hat s$ an estimate of $s$,
  $$\mathrm{SNR}(\hat s) = 10\log_{10}\frac{\sum_{n\ge N_w} s[n]^2}{\sum_{n\ge N_w}(\hat s[n]-s[n])^2}\ \text{dB},
  \qquad \Delta\mathrm{SNR} = \mathrm{SNR}(e) - \mathrm{SNR}(d).$$
  Secondary: $\Delta$SNR over the first second (adaptation speed), mean absolute
  error $|e-s|$ at the R-peaks of $s$ (ECG distortion), and runtime (median of 3
  runs after a warm-up call, filtering only). The clean $s$ is used only for scoring.
* **Statistics.** For each test recording $k$ the paired difference
  $D_k = \Delta\mathrm{SNR}_k^{\text{NLMS}} - \Delta\mathrm{SNR}_k^{\text{LMS}}$;
  we report $\bar D \pm t_{0.975,\,K-1}\, s_D/\sqrt K$ with $K = 20$, sample
  standard deviation $s_D$ and Student-$t$ quantile $t$. A 95% confidence
  interval (CI) that excludes 0 indicates a real difference.

## 4 Results

| Condition | LMS $\Delta$SNR | NLMS $\Delta$SNR | Ablation $\Delta$SNR | NLMS − LMS [95% CI] | NLMS better |
|---|--:|--:|--:|:-:|:-:|
| scale 0.3 | **7.64** | 7.03 | 7.56 | −0.60 [−0.80, −0.40] | 0/20 |
| scale 1 (tuning) | 16.21 | **16.38** | 16.28 | +0.17 [+0.06, +0.29] | 18/20 |
| scale 3 | 8.87 | **22.43** | 9.99 | **+13.56 [+13.15, +13.97]** | 20/20 |
| pathway change | 13.42 | 13.48 | 13.25 | +0.06 [−0.02, +0.13] | 14/20 |
| leakage 0.2 | 9.46 | 9.68 | 9.59 | +0.23 [+0.10, +0.36] | 15/20 |

: Mean SNR improvement (dB, after warm-up, test recordings) and the paired NLMS − LMS difference.

![Left: per-recording SNR improvement. Right: paired mean differences with 95% CIs (NLMS − LMS and NLMS − ablation).](../results/figures/comparison.png)

![Mean squared error $(e-s)^2$ over time, averaged over the 20 test recordings in 0.1 s blocks (log scale).](../results/figures/learning_curves.png)

* **Louder reference ($a=3$): hypothesis supported.** NLMS gains 13.6 dB and wins on
  all 20 recordings. Here $E \approx 9 \times 2.17 = 19.5$, so
  $\mu E \approx 0.97$, far above the conservative stability bound $\mu E < 2/3$ [3]:
  the small-step approximation fails and LMS fluctuates strongly (learning curves). Its R-peak error is 0.58 versus 0.05 for NLMS, so LMS also
  distorts the ECG. The ablation is almost as bad as LMS (NLMS − ablation
  +12.4 [+12.0, +12.8] dB), so **the gain comes from the live normalisation**.
* **Tuning scale ($a=1$): equivalent.** $\tilde\mu/E \approx 0.1/2.17 = 0.046 \approx \mu$,
  so the two updates almost coincide and the predicted misadjustments are equal
  ($0.05\cdot 2.17/2 \approx 0.054$ versus $0.1/1.9 \approx 0.053$). The 0.17 dB
  difference is statistically detectable but practically negligible.
* **Quieter reference ($a=0.3$): hypothesis not supported.** NLMS is 0.6 dB worse on
  every recording. LMS's effective step shrinks with $a^2$, which lowers its
  misadjustment ($\approx 0.005$) but slows it down. NLMS keeps $\mathcal M\approx 0.053$
  and adapts faster: first-second $\Delta$SNR 6.1 versus 2.9 dB. Because the ECG
  $s$ is the dominant part of $e$, it drives the weight jitter, and NLMS has a
  higher R-peak error (0.047 versus 0.021). This is the usual speed versus
  steady-state accuracy trade-off.
* **Stress cases.** After the pathway change both methods re-converge at the same
  rate (difference CI includes 0). With leakage the error grows over time for
  every method because the filter starts to cancel part of the ECG; NLMS does not
  fix a violated model assumption.
* **Cost.** Median runtime per 12 s recording: LMS 3.8 ms, NLMS 5.1 ms (+35%),
  ablation 3.9 ms (pure-Python loop, Apple M4).

## 5 Conclusion and limitations

Tuned once at $a=1$, NLMS matches LMS there, is far more robust when the reference
becomes louder (+13.6 dB), and is slightly worse when it becomes quieter (−0.6 dB),
at about 35% more computation. The ablation shows that the benefit comes from the
normalisation itself. Limitations: synthetic signals only; settings were tuned at
one scale on purpose (re-tuning LMS for each scale would remove most of its scale-3
loss); the smallest filter tried was $M = 4$; the misadjustment formulas are
approximations used only to explain trends; runtimes are from one machine.

**Reproducibility.** `python run_experiments.py --config configs/final.json`
regenerates every number and figure here (about 7 s); `python -m pytest` runs 45
tests (hand-computed LMS/NLMS steps, scale invariance, ablation = LMS, a match
with the guide's generator, and an end-to-end run). Seeds, versions and the
frozen settings are saved in `results/params.json`.

**AI use.** Claude Code (Anthropic) was used, following the course guidance, to
help plan, write code and tests in small reviewed chunks, and draft this report.
I chose the track, change and protocol, ran and checked every result, and can
explain all code and claims. Details: `docs/ai_usage.md`.

## References

[1] N. V. Thakor and Y.-S. Zhu, "Applications of adaptive filtering to ECG analysis:
noise cancellation and arrhythmia detection," *IEEE Trans. Biomed. Eng.*, 38(8),
pp. 785–794, 1991.\
[2] J. Nagumo and A. Noda, "A learning method for system identification,"
*IEEE Trans. Automatic Control*, 12(3), pp. 282–287, 1967.\
[3] S. Haykin, *Adaptive Filter Theory*, 5th ed., Pearson, 2014.
