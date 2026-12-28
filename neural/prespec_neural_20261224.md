# Pre-specification: intervals of neural counterfactual models, before and after calibration (tumour benchmark)

Recorded 2026-12-24 20:21 JST, before any run on the evaluation patients (seeds 2701 and 2702). Development used separate patients (seeds 9901 and
9902, one repetition per setting, G-Net with 64 hidden units); its results are not reported as evidence.

**Question.** (i) How far is the coverage of the 90% interval that a neural model gives by itself from 0.90 for counterfactual outcomes?
(ii) Does the truncated doubly robust calibration of Algorithm 1 repair it, with the same model as the outcome model?

**Patients.** The units of the published tumour runs: policy A (seed 2701, n = 5,000) and policy B (seed 2702, n = 10,000), targets
"no treatment" and "radiotherapy on the first day", K = 1..5 (policy B with radiotherapy: K <= 4), 10,000 test patients, repetitions
0-49. A cell is a setting and a horizon: 19 cells.

**Models.** Trained once per policy on 10,000 separate patients (seeds 3801 and 3811), 2,000 further patients for early stopping and residuals.
- G-Net (Li et al. 2021), own implementation: LSTM (32 hidden units) for the next day's change of the log volume, 200 simulated paths,
  5% and 95% quantiles. Five training seeds; repetition r uses seed r mod 5.
  - G1, as published: residuals drawn from all held-out residuals.
  - G2, stronger variant: residuals drawn from held-out days with the same treatment.
  - G3: G2 as a deep ensemble of the five networks (own interval only).
- BNCDE (Hess et al. 2024), public code, commit 2f926a0, model class unmodified, hyperparameters of the paper (drift 16-64-64-64-16,
  diffusion 0.001, hidden size 8, batch 64, 10 Monte Carlo samples in training and 100 in prediction, patience 10), one model per horizon
  K in {1, 3, 5}, trained on the same patients, log volume. Needs a GPU; run separately. Repetitions 0-19.

**Calibration.** Score |y - c(h1)| / w(h1), c and w the centre and width of the model's own interval. Algorithm 1 as in seqconf_main.c
(logistic propensities, 0.99-quantile truncation, same grid rule); m_k from 100 forward simulations of the same G-Net (for BNCDE: of G2),
independent of the simulations that define the interval.

**Criteria** (means over repetitions; ESS: effective sample size of the true weights).
- N1: the largest |coverage - 0.90| of the model's own interval over the 19 cells exceeds 0.05 (for G1, G2, G3 and BNCDE separately).
- N2: after calibration |coverage - 0.90| <= 0.02 in at least 80% of the cells with mean ESS >= 50. (Not all: in the published runs
  radiotherapy first under policy B is under-covered at K = 1 with every method.)
- N3: the mean |coverage - 0.90| over all cells is smaller after calibration than before (G1, G2, BNCDE separately).

Reported in any case: every cell, mean width, interval score, g-computation and path IPW with the same score, cells with ESS < 50.
No setting, model or criterion is changed after the run.

Addendum (2026-12-24 20:22 JST, before the evaluation run). The only use of evaluation patients so far was repetition 0 of two settings, to check that the
Python calibration reproduces the published split conformal and path IPW rows (it does, to five decimals); no neural model was involved.
