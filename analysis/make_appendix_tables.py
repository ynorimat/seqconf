"""
make_appendix_tables.py -- appendix B tables (2026-12-19). Every number is read from result files; none is typed.
usage: python make_appendix_tables.py SUMMARY_CSV VALIDATION_DIR COPPF_DIR OUT_DIR
  SUMMARY_CSV    experiments/main/results/summary_main_20261219_fix.csv (aggregate.py output)
  VALIDATION_DIR tumour simulator check: c_factual_gamma{0,2,10}.csv and py_factual_gamma{0,2,10}.csv
  COPPF_DIR      COPP replication following the authors' pipeline (copp_faithful.c): {pub,S1,S2,S3}_n{2000,20000}.csv
"""
import csv
import math
import os
import sys

TUM, VAL, COPPF, OUT = sys.argv[1:5]
os.makedirs(f'{OUT}/tabs', exist_ok=True)
rows = list(csv.DictReader(open(TUM)))


def tum(pol, t, K, m, seed, n=None, mu='ols'):
    r = [x for x in rows if x['policy'] == pol and x['target'] == t and x['mu_model'] == mu and x['K'] == str(K)
         and x['method'] == m and x['seed'] == seed and (n is None or x['n'] == n)]
    assert len(r) <= 1, (pol, t, K, m, seed, n, len(r))
    return r[0] if r else None


def f3(x): return f'{float(x):.3f}'
def f2(x): return f'{float(x):.2f}'


# ---------------- B.3: other tumour settings, same layout as Table 1 ----------------
T1 = [('Split conformal on followers', 'naive'), ('Baseline weighting (COPP-type)', 'baseW'),
      ("Path IPW (H\\'ajek)", 'ipw'), ('Path WCP, estimated weights, capped', 'wcp_capB'),
      ('Path WCP, true weights$^\\dagger$', 'wcp_oracle'), ('g-computation', 'gcomp_hist'),
      ('Doubly robust, $L=\\infty$', 'dr_hist'), ('Doubly robust, truncated (ours)', 'dr_hist_trunc')]
panels = [('Policy A, no treatment ($n=5{,}000$)', '0', 'none', '2701'),
          ('Policy A, radiotherapy on the first day ($n=5{,}000$)', '0', 'radio1', '2701'),
          ('Policy B, radiotherapy on the first day ($n=10{,}000$)', '1', 'radio1', '2702')]
lines = []
for title, pol, t, seed in panels:
    Ks = [K for K in range(1, 6) if tum(pol, t, K, 'dr_hist_trunc', seed)]
    Km = max(Ks)
    lines.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{title}}}}}\\\\")
    for lab, m in T1:
        cells = [f3(tum(pol, t, K, m, seed)['coverage']) if K in Ks else '--' for K in range(1, 6)]
        r = tum(pol, t, Km, m, seed)
        w = '--' if r['width_cm'] in ('nan', '') else f2(r['width_cm'])
        lines.append(f"{lab} & " + ' & '.join(cells) + f" & {w} & {100 * float(r['frac_inf']):.0f}\\\\")
    ess = [f"{float(tum(pol, t, K, 'oracle', seed)['ess_true']):.0f}" if K in Ks else '--' for K in range(1, 6)]
    lines.append("Effective sample size (true weights) & " + ' & '.join(ess) + " & & \\\\")
    if title != panels[-1][0]:
        lines.append('\\midrule')
open(f'{OUT}/tabs/tab_app_tumour_other.tex', 'w').write('\n'.join(lines) + '\n')

# ---------------- B.4: per-threshold logistic ICE and TMLE (policy B, no treatment) ----------------
T4 = [('ICE, logistic, g-computation', 'gcomp'), ('ICE, logistic, doubly robust', 'dr'),
      ('ICE, logistic, doubly robust, truncated', 'dr_trunc'), ('ICE, logistic, doubly robust, true propensities', 'dr_truepi'),
      ('ICE, logistic, targeted (TMLE)', 'tmle'), ('Transition model (history), g-computation', 'gcomp_hist'),
      ('Transition model (history), doubly robust, truncated (ours)', 'dr_hist_trunc')]
lines = []
for lab, m in T4:
    lines.append(f"{lab} & " + ' & '.join(f3(tum('1', 'none', K, m, '2702')['coverage']) for K in range(1, 6)) + '\\\\')
open(f'{OUT}/tabs/tab_app_ice.tex', 'w').write('\n'.join(lines) + '\n')

# ---------------- B.5: calibration sample size (policy B, no treatment) ----------------
sizes = [('2000', '2721'), ('5000', '2722'), ('10000', '2702'), ('20000', '2724')]
lines = []
for n, seed in sizes:
    d = []
    for K in range(1, 6):
        r = tum('1', 'none', K, 'dr_hist_trunc', seed, n=n)
        d.append('--' if r is None else (f3(r['coverage']) + (f"$^{{({r['reps']})}}$" if int(r['reps']) < 100 else '')))
    b = tum('1', 'none', 4, 'baseW', seed, n=n); w = tum('1', 'none', 4, 'wcp_capB', seed, n=n)
    e = tum('1', 'none', 4, 'oracle', seed, n=n)
    lines.append(f"{int(n):,}".replace(',', '{,}') + ' & ' + ' & '.join(d) + f" & {f3(b['coverage'])} & {100 * float(w['frac_inf']):.0f} & {float(e['ess_true']):.0f}\\\\")
open(f'{OUT}/tabs/tab_app_n.tex', 'w').write('\n'.join(lines) + '\n')

# ---------------- B.2: simulator validation (C port against the Python original) ----------------
def vrow(fn, t):
    return next(r for r in csv.DictReader(open(fn)) if r['t'] == str(t))
lines = []
for g in ['0', '2', '10']:
    for t in [10, 29]:
        c = vrow(f'{VAL}/c_factual_gamma{g}.csv', t); p = vrow(f'{VAL}/py_factual_gamma{g}.csv', t)
        cell = lambda col, fmt: f"{fmt(c[col])} / {fmt(p[col])}"
        lines.append(f"{g} & {t} & {cell('alive', f3)} & {cell('diam_mean', f2)} & {cell('diam_q50', f2)} & "
                     f"{cell('diam_q90', f2)} & {cell('chemo_rate', f3)} & {cell('radio_rate', f3)}\\\\")
open(f'{OUT}/tabs/tab_app_validation.tex', 'w').write('\n'.join(lines) + '\n')

# ---------------- B.6: COPP replication following the authors' pipeline ----------------
def crow(fn, H, m):
    return next(r for r in csv.DictReader(open(fn)) if r['H'] == str(H) and r['method'] == m)
lines = []
labs = [('pub', 'Example 3 of \\citet{zhang2023copp}'), ('S1', 'S1: $B_1=3$'), ('S2', 'S2: $B_1=3$, $E_1=-3$'),
        ('S3', 'S3: always treat, $B_1=3$, $G=0.5$')]
for key, lab in labs:
    for n in ['2000', '20000']:
        fn = f'{COPPF}/{key}_n{n}.csv'
        cells = []
        for m in ['copp_faithful', 'copp_e_oracle', 'path_oracle']:
            for H in [3, 5]:
                r = crow(fn, H, m)
                ok = r['coverage_mean'] not in ('nan', '-nan') and int(r['reps_used']) * 2 >= int(next(csv.DictReader(open(fn)))['reps_used'])
                cells.append(f3(r['coverage_mean']) if ok else '--')
        reps = crow(fn, 3, 'copp_faithful')['reps_used']
        nfmt = f"{int(n):,}".replace(',', '{,}'); rfmt = f"{int(reps):,}".replace(',', '{,}')
        lines.append(f"{lab} & {nfmt} & {rfmt} & " + ' & '.join(cells) + '\\\\')
open(f'{OUT}/tabs/tab_app_copp.tex', 'w').write('\n'.join(lines) + '\n')
mx = max(float(r['coverage_se']) for k, _ in labs for n in ['2000', '20000'] for r in csv.DictReader(open(f'{COPPF}/{k}_n{n}.csv'))
         if r['coverage_se'] not in ('nan', '-nan') and int(r['H']) in (3, 5))
open(f'{OUT}/tabs/app_facts.tex', 'w').write(f"\\newcommand{{\\coppMaxSE}}{{{math.ceil(mx * 1000 - 1e-9) / 1000:.3f}}}\n")   # rounded up
print('appendix tables ok; max COPP MCSE', mx)
