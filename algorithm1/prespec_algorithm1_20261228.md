# Algorithm 1 as printed, on the tumour benchmark (fixed before the run, 28 December 2026)

Question: how far are the reported results, which use an unrounded truncation level, sorting and linear interpolation, from the procedure that
Theorem 2 with Remark A.4 covers?

Procedure "alg1": truncation level = 0.99 quantile of the calibration followers' estimated weights, rounded down to 2^(j/4); running maximum of the
estimate over the grid; threshold = smallest grid point that reaches 0.90 (no interpolation, no sorting), +infinity if none does.

Runs: the four main settings (policies A and B, no treatment and radiotherapy first), 100 repetitions, same random numbers and nuisance models as the
published runs, ten-day and one-day outcome models. No other setting. The intensive-care benchmark is not run (its data are not on this computer).

Reported for every setting and horizon: coverage, share of whole lines and width relative to the oracle interval, next to the default. There is no
success criterion. Expected: the threshold is the next grid point above the crossing of the running maximum, so coverage and width should be slightly
larger than for the default where the estimate is monotone. Check: all rows of the methods already published must be identical.
