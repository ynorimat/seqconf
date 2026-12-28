# Pre-specification of the confirmation run (English translation of the record written before the run)

Recorded: 2026-12-19 09:11:57 JST (the confirmation run had not been started at this time).

## Purpose

In the first (exploratory) semi-synthetic run, the outcome model (transition model) was changed from the three-hour
to the twelve-hour version after seeing the results. Here the choice is fixed by a rule that depends on the data
only, and the proposed method is checked on settings that have not been used.

## Choice of the outcome model (pn19_exp.py, version of 2026-12-19; pn19_exp_preregistered.py in this package)

Split the nuisance sample into two halves. On one half, fit the three-hour and the twelve-hour transition models; on
the other half, simulate y one to six hours ahead from the start under the target actions. Sum the CRPS over the
patients who followed the target up to each hour, add the two ways of splitting, and choose the model with the
smaller total. The calibration and test splits are not used for the choice.

## Settings (all new)

| Item | Value |
|---|---|
| Cohort | patients with at least 25 hours; their first 25 hours (start T0 = 18 hours, horizon up to 6 hours) |
| Seed of the random functions | dgp_seed = 11 (7 in the first run) |
| Covariates of the outcome function | MAP, O2Sat, Creatinine |
| Confounding function of treatment 1 | Resp, HR, Glucose |
| Confounding function of treatment 2 | Temp, DBP, Platelets |
| Other generating parameters | as in the first run (b1 = b2 = -1.5, wy1 = 1.5, wy2 = 1.0, wx = 0.5, effect -1, window 20 hours, noise 0.2) |
| Repetition seed | seed = 21 |
| Settings | target none / t1first x gamma = 1, 2: four settings, 50 repetitions each, 6,000 patients per split, 8,000 test patients |

## Success criteria

Proposed method = dr_sel_trunc (transition model chosen by the rule above + doubly robust + truncated weights).

- S1: in all four settings and for K = 1..6, the mean coverage of the proposed method is at least 0.885.
- S2: in all four settings at K = 6, the distance between the coverage of the proposed method and 0.90 is smaller
  than for both baseline weighting (baseW) and path IPW (ipw).

Results are reported for all methods, whether or not the criteria are met. Any change of settings or methods after
this confirmation run is recorded as a separate experiment.
