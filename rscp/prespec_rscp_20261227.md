# Comparison with RSCP on the tumour benchmark: settings and reporting rule, fixed before the run

Recorded 2026-12-27, before any repetition of the comparison was computed.

## Question

Paul, Kuchibhotla and Tchetgen Tchetgen (arXiv 2508.15489) calibrate prediction sets when outcomes are lost to dropout in
several stages. Read for a treatment sequence, their first procedure (RSP) is our calibration without truncation. Their
second procedure (RSCP) has finite-sample coverage when the propensities are correct and the weights bounded. How do its
coverage and width compare with those of our truncated calibration when both use the same data and the same nuisance models?

## Adaptation of RSCP

- Dropout at stage k = first departure from the planned sequence at decision k. Target: the whole population (in the original,
  the units observed only at baseline), so the first-stage weight is 1/pi_1 and the estimating function is that of our eq. (3).
- Splits: nuisance models on the nuisance sample; initial threshold s0 on the training sample; calibration on the calibration
  sample. All methods therefore calibrate on the same n patients.
- s0 is the root of the estimating function without its indicator term (Algorithm 5, step 2). The regressions are frozen at s0.
- Correction for the new patient: the infimum of the estimating function over trajectories (their general Algorithm 2). For
  weights at most B it is -(B - 1), which is smaller in size than the constant K*B/(n+1) of their Algorithm 5 and so favours RSCP.
- B: the largest estimated weight seen in the training, nuisance and calibration samples. The paper does not say how to
  choose B; a true upper bound would be larger and the intervals wider.
- If no threshold satisfies the inequality, the interval is the whole line.

Variants: `rscp` (untruncated weights); `rscp_trunc` (weights truncated at our default level L, the 0.99 quantile of the
calibration followers' weights, and B = L); `rsp` (first root on the grid, no rearrangement).

## Settings

Tumour benchmark, the four main settings with the random numbers of the published runs, 100 repetitions each, K = 1..5:
policy B (n = 10,000) and policy A (n = 5,000), no treatment and radiotherapy first. Outcome model with ten days of history
(main) and with one day (misspecified in most settings). For policy B without treatment also the policy model without the
growth rate (misspecified). RSCP with the true weights is an implementation check, not a competitor.

## Checks

1. The rows of the published methods must be reproduced exactly.
2. RSCP with true weights must have mean coverage of at least 0.895 in every setting and horizon (theory: at least 0.90 up to
   the choice of B and Monte Carlo error).
3. An independent implementation in Python on a small discrete example with known propensities and a wrong outcome model must
   give coverage of at least 0.90 within Monte Carlo error.

## Reporting rule

All settings, horizons and variants are reported, whatever the result. For each: mean coverage, share of repetitions with
the whole line, and mean width relative to the oracle interval over the repetitions with a finite interval.

- If RSCP covers within 0.02 of 0.90 and returns the whole line in at most 5% of the repetitions wherever our calibration
  does, the paper will say that the two are interchangeable there and that RSCP has the stronger guarantee.
- If the truncated variant of RSCP does so more widely than RSCP itself, the paper will say that it is a good alternative to
  our default.
- If RSCP is better calibrated than our method in some setting, the paper will name the setting.

## Correction after a first run (added 2026-12-27)

A first complete run had a programming error in the new code: the point prediction of the training patients was not set, so
the initial threshold s0 sat at the top of the grid. The checks above could not reveal it, because the guarantee of RSCP holds
for any s0; it was found by looking into the variants with truncated weights and with the wrong policy model, whose coverage
was far too low. The error was corrected and everything was run again; settings, variants and reporting rule are unchanged.
Added check 4: the g-computation value of the calibration sample at s0 must be close to 0.90 (within 0.02 on average).
The results of the first run are not used.

## Outcome of the checks (added after the corrected run)

1. All rows of the published methods were reproduced exactly (29,283 rows).
2. Smallest mean coverage of RSCP with the true weights: 0.902.
3. Discrete example (`check_rscp.py`): coverage 0.908 or more for n = 60 to 3,000.
4. Without treatment and with the ten-day model the g-computation value at s0 was between 0.893 and 0.900. Elsewhere it
   was between 0.872 and 0.976. The check was worded too narrowly: s0 includes the weighted correction of all stages but the
   last, so it leaves the g-computation root where the outcome model is wrong, and it is noisy where the weights are large. An independent
   implementation (`check_rscp.py`) gave the same s0 and thresholds up to simulation error in three repetitions.

## Note (added 2026-12-28)

"The guarantee of RSCP holds for any s0" above is too strong for the version used here, whose target is the whole population.
The argument also needs the average of the estimating function at r = +infinity over the calibration patients and the new one
to reach 1 - alpha; see Appendix C.10 of the paper and part 4 of `theory_checks/check_review_20261228.py`. The results are unchanged.
