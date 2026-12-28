# Intensive-care benchmark: Algorithm 1 as stated, RSCP, and patients with little overlap (fixed before the run)

Recorded 28 December 2026, before any repetition on the real cohort. The program was tested on a cohort of random numbers only.

**Settings.** The four confirmation settings of Table 4 (start at 18 hours; no treatment and treatment 1 first; gamma = 1 and 2), horizons K = 1..6,
with the random numbers of the published run. Repetitions 0-49 are those of Table 4 and are the primary result. Repetitions 50-99 are new and are
reported together with them as a second column. No other setting is run.

**What is added** (outcome model chosen by the rule of the confirmation run, estimated propensities):
1. `dr_sel_alg1`: Algorithm 1 as stated: level rounded down to 2^(j/4), running maximum, first grid point that reaches 0.90, no interpolation.
2. `rsp_sel`, `rscp_sel`, `rscp_sel_trunc`: the two procedures of Paul et al. (2025) as adapted in Appendix C.10; initial threshold on the training
   split; B = largest estimated weight in the three splits (for `rscp_sel_trunc` weights truncated at our level L and B = L).
   `rscp_sel_true` (true weights) is a check, not a competitor.
3. `<method>@low`, `<method>@high`: coverage among the 20% of the test patients with the smallest estimated probability of following the
   sequence, and among the others.

**Checks.** All rows of the published run (repetitions 0-49) must be reproduced. RSCP with the true weights must cover at least 0.895 on average in every
setting and horizon; if it does not, this is reported.

**Reporting.** Every setting and horizon: mean coverage, share of whole lines, width relative to the oracle interval, and for (1) the paired difference
from the default calibration with its standard error. For (2) the rule of the tumour comparison: the number of the 24 settings and horizons in which the
coverage is within 0.02 of 0.90 and at most 5% of the repetitions return the whole line. For (3) the coverage of every method in both groups. All results
are reported whatever they are; there is no success criterion.
