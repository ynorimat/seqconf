"""
aggregate.py -- summarise the per-repetition rows of seqconf_main (RAW_OUT files) into one table.
usage: python aggregate.py raw_dir_or_files... > summary.csv
Per configuration (all columns before 'rep'), horizon K and method: number of repetitions, mean coverage,
its Monte Carlo standard error, 5th percentile, mean width, mean share of infinite intervals, share of flagged
grid crossings, mean followers / ESS / mu RMSE.
"""
import csv
import glob
import math
import os
import sys
from collections import OrderedDict, defaultdict

KEYS = ['policy', 'gamma', 'win', 'incl', 't0', 'target', 'c0', 'score', 'noise', 'mu_model', 'n', 'n_test', 'seed']


def files_of(args):
    out = []
    for a in args:
        out += sorted(glob.glob(os.path.join(a, '*.csv'))) if os.path.isdir(a) else [a]
    return out


def main():
    groups = OrderedDict()
    for fn in files_of(sys.argv[1:]):
        for r in csv.DictReader(open(fn)):
            key = tuple(r[k] for k in KEYS) + (int(r['K']), r['method'])
            groups.setdefault(key, []).append(r)
    w = csv.writer(sys.stdout)
    w.writerow(KEYS + ['K', 'method', 'reps', 'coverage', 'coverage_mcse', 'coverage_p05', 'width_cm',
                       'frac_inf', 'flag_rate', 'followers_cal', 'ess_est', 'ess_true', 'mu_rmse_cf'])
    for key, rows in groups.items():
        reps = {}
        for r in rows:          # one row per repetition (a later chunk overrides an earlier one)
            reps[r['rep']] = r
        rows = list(reps.values())
        R = len(rows)
        cov = sorted(float(r['coverage']) for r in rows)
        m = sum(cov) / R
        sd = math.sqrt(sum((c - m) ** 2 for c in cov) / (R - 1)) if R > 1 else float('nan')
        wid = [float(r['width_cm']) for r in rows if r['width_cm'] not in ('nan', '-nan')]

        def mean(col):
            v = [float(r[col]) for r in rows]
            return sum(v) / len(v)
        w.writerow(list(key) + [R, f'{m:.4f}', f'{sd / math.sqrt(R):.4f}', f'{cov[int(0.05 * (R - 1))]:.4f}',
                                f'{sum(wid) / len(wid):.4f}' if wid else 'nan', f"{mean('frac_inf'):.4f}",
                                f"{mean('flag'):.3f}", f"{mean('followers_cal'):.1f}", f"{mean('ess_est'):.1f}",
                                f"{mean('ess_true'):.1f}", f"{mean('mu_rmse_cf'):.4f}"])


if __name__ == '__main__':
    main()
