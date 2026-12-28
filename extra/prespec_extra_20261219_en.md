# Pre-specification of the additional experiments (recorded before they were run)

Recorded: 2026-12-19 18:32 JST (time of the first save of the original document; neither experiment had been run).
This is an English translation of the original document; the content is unchanged.

## Aim

To fix, before seeing any result, the design and the success criteria of two experiments that address two weaknesses.

1. In the semi-synthetic intensive-care benchmark, g-computation performed as well as the doubly robust (DR)
   calibration. In practice, the analyst does not know which outcome model is right. We prepare five plausible outcome
   (transition) models and compare how much the coverage of g-computation and of the DR calibration depends on the
   choice (experiment X1).
2. Where overlap is poor, the bound of Theorem 2 is not informative. On the tumour simulator we measure how the sampling
   term at the default truncation level, the truncation level chosen for the bound (bound-aware L) and the coverage
   change as the sample size n grows (experiment X2).

## Experiment X1: multiverse of outcome models (semi-synthetic intensive-care benchmark)

Code: `pn19_multiverse.py` (SHA-256 `e91db72f192b51214c3cb2e638a923ca7ec4b4f1941906b1015889b9679e24b7`): the code of the
confirmation run (`pn19_confirm.py`) plus three transition models and a selection rule. The new models use their own
random streams, so the rows of the existing methods are computed with the random numbers of the confirmation run and
agree with the published results.

### Outcome models (all fitted on the nuisance split and simulated forward with resampled residuals)

| Name | Content |
|---|---|
| `h1` | linear, one hour of memory (y_t only; hour, cumulative treatment exposures, covariates, sex and age, treatments, treatment x y_t) |
| `tr` | linear, three hours of memory (existing) |
| `tr2` | linear, twelve hours of memory (existing) |
| `r12nx` | linear, twelve hours of memory, without covariates, sex and age (outcome and treatment history only) |
| `gbm` | gradient-boosted trees (scikit-learn defaults, early stopping on 10% for validation, random_state 0), same features as `tr2`; the residuals for the bootstrap come from 2-fold cross-fitting over patients |
| `sel5` | the one of the five with the smallest value of the rule of the confirmation run (sum of the CRPS of the simulated values of followers of the target, over a 2-fold split of the nuisance sample) |

### Methods (for each model m)

- `gcomp_m`: g-computation
- `dr_m_trunc`: proposed method (default truncation level = 0.99 quantile of the estimated weights of the calibration
  followers). **Main comparison.**
- `dr_m_trunc_b`: bound-aware truncation level (same rule as in Section 7)
- `dr_m`: no truncation

All existing methods (baseline weighting, path IPW, true weights, `sel`, etc.) are also written.

### Settings

- Primary: the four settings of the confirmation run (start at 18 hours, dgp_seed 11, seed 21, no treatment /
  treatment 1 first x gamma = 1, 2). Repetitions 0-99 (0-49 with the random numbers of the published confirmation run).
- Secondary: the six settings of the exploratory run (start at 12 hours, dgp_seed 7, seed 1, no treatment with
  gamma = 0.5, 1, 2, 3, treatment 1 first with gamma = 1, 2; confounding function of treatment 2 on SBP, Resp, O2Sat).
  Repetitions 0-99. Because the code is the confirmation version, the numbers do not coincide with the published
  exploratory run.
- 6,000 patients per split, 8,000 test patients, 100 simulations.

### Metrics

For each cell (setting, K), from the mean coverage (100 repetitions) of each of the five models:

- worst coverage (minimum over the five models)
- spread (maximum minus minimum over the five models)
- worst deviation (maximum over the five models of |coverage - 0.90|)

We also report the width of the intervals (ratio to the oracle interval), the share of infinite intervals and the
frequency with which `sel5` chose each model.

### Criteria (primary settings only; comparing gcomp_m and dr_m_trunc)

- **M1**: in all 12 cells with K = 1-3, the worst coverage of `dr_m_trunc` is at least 0.885.
- **M2**: in at least 16 of the 24 cells (4 settings x K = 1-6), the spread of `dr_m_trunc` is smaller than that of
  `gcomp_m`.
- **M3**: the worst deviation averaged over the 24 cells is smaller for `dr_m_trunc` than for `gcomp_m`.

## Experiment X2: sample size and the bound (tumour simulator)

Code: the published `seqconf_main.c` (v7, SHA-256 `d30815f21a68b67ac97787e8812e2edbbdf01ec713a5862b3f3570567bde106b`),
built for Windows for the workstation (`seqconf_main.exe`, SHA-256
`33c7536c1245188e5e661f5f465297736f4e26016bc26bf03af034be343ce3db`). The code is not changed. The ICE estimators (gcomp,
dr, dr_trunc, tmle, dr_truepi) use no random numbers and are skipped (`SKIP_ICE=1`; the results of the other methods do
not change).

### Settings (100 repetitions each, 10,000 test patients)

| Policy | Target | n (new) | seed | Existing point |
|---|---|---|---|---|
| A | no treatment, radiotherapy on the first day only | 10k, 20k, 40k, 80k, 160k | 2801-2805 (shared between targets) | n = 5k (seed 2701) |
| B (kappa = 20) | no treatment, radiotherapy on the first day only | 20k, 40k, 80k, 160k | 2811-2814 (shared between targets) | n = 10k (seed 2702) |

The other parameters of policies A and B are those of the main experiment.

### Metrics

- Mean coverage of all methods; in particular g-computation, default truncation and bound-aware truncation with the
  ten-day model (`*_hist`, nearly right) and the one-day model (`*_sim`, wrong).
- The sampling term s_n at the default truncation level (same formula as Table 11; median of the per-repetition values).
- The median bound-aware L and its sampling term, and the share of repetitions in which the bound is at most 0.05.
- For each K, the smallest n at which s_n <= 0.05 at the default level.

### Predictions (descriptive; no criteria)

- P1: the s_n at the default level decreases with n.
- P2: the bound-aware L increases with n.
- P3: under policy A with no treatment, the coverage of `dr_sim_trunc_b` with the one-day (wrong) model approaches 0.90
  as n grows.
- P4: the coverage of `dr_hist_trunc` at the default level is close to nominal for every n.

## Real data

We considered HeartSteps V1 (micro-randomized trial, CC BY 4.0, 37 participants, five randomizations a day). With the
known randomization probabilities the counterfactual coverage can be estimated without bias, but with so few
participants the standard error is 0.06-0.09 even for K = 2-3, too large for validation. It is not done here.

## Done before the run

- With the X1 code, two confirmation settings (no treatment gamma = 1, treatment 1 first gamma = 2) were run for one
  repetition to measure the time. The rows of the existing methods (126 and 186 rows) agreed exactly with the published
  results. The coverage values of the new methods were not looked at. These outputs are not used (the same repetitions
  are recomputed in the main run).
- The Windows build of X2 first computes two repetitions of the main experiment (policy A, no treatment, n = 5,000) and
  compares them with the published results of the Linux build.

All results are reported for all methods, whether or not the criteria are met. Settings or methods changed after the
main run are recorded as a separate experiment. Changes needed to fix run-time errors (that do not change the design) are
recorded with their content and reason.
