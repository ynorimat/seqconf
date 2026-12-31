# Intensive-care benchmark: the truncation level sqrt(n) (design recorded before this run, 31 December 2026)

**What was known.** The results of the confirmation run and of its second run (`icu/alg1`) were known. In an exploratory comparison in another session
(the two settings with gamma = 2, K = 6, 50 repetitions; its result files are not part of this package) sqrt(n) had given a smaller typical deviation
than the percentile level for treatment 1 first (0.020 against 0.063) and a larger one without treatment (0.016 against 0.010). The comparison is
therefore post hoc. This run repeats it with a fixed design on all four confirmation settings and all horizons, so that no setting is selected.

**Settings.** The four confirmation settings of Table 4 (start at 18 hours; no treatment and treatment 1 first; gamma = 1 and 2), K = 1..6, with the random
numbers of the published run. Repetitions 0-49 are the primary result; repetitions 50-99 are reported with them as a second column.

**Compared, all with the first grid crossing of Algorithm 1 as stated** (n = 6,000 calibration patients, sqrt(n) = 77.5):
1. the 0.99 quantile of the calibration followers' weights, rounded down to 2^(j/4) (`dr_*_alg1`);
2. sqrt(n) (`dr_*_root`);
3. no truncation (`dr_*_inf_alg1`);
4. g-computation (`gcomp_*_alg1`).
Outcome models: the one chosen by the rule of the confirmation run (`sel`, primary), and the two fixed transition models with 3 hours (`tr`) and 12 hours (`tr2`) of memory.

**Check.** All rows that were published before must be reproduced exactly.

**Reporting.** Every setting, horizon and outcome model: mean coverage and typical deviation (root mean square of the coverage minus 0.90), with the paired
difference of the absolute deviations between (1) and (2) and its standard error. All results are reported whatever they are; there is no success criterion.
