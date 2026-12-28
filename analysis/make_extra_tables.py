"""make_extra_tables.py -- tables, figure and numbers for the additional experiments X1 and X2
(prespec_extra_20261219.md), from the summaries written by aggregate.py. Numbers are never typed by hand.

    python make_extra_tables.py X1_SUMMARY_DIR X2_SUMMARY_DIR OUT

X1_SUMMARY_DIR: summary/ of the X1 run (x1_summary.csv, x1_models.csv, x1_sel5_choice.csv)
X2_SUMMARY_DIR: summary/ of the X2 run (x2_summary.csv, x2_sampling.csv, x2_boundaware.csv, x2_minimal_n.csv)
outputs: OUT/tabs/tab_multiverse.tex, tab_app_multiverse.tex, tab_app_multiverse_pn.tex, tab_app_nscale.tex,
         tab_app_nscale_s.tex, extra_facts.tex; OUT/figs/fig_nscale.pdf
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

X1, X2, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(f'{OUT}/tabs', exist_ok=True); os.makedirs(f'{OUT}/figs', exist_ok=True)
F = {}                                     # macros for the text


def f3(x):
    return f'{x:.3f}'


# =================================================================================================== X1
t1 = pd.read_csv(f'{X1}/x1_summary.csv')
MODELS = [('h1', 'Linear, 1 h'), ('tr', 'Linear, 3 h'), ('tr2', 'Linear, 12 h'), ('r12nx', 'Linear, 12 h, no covariates'),
          ('gbm', 'Boosted trees, 12 h'), ('sel5', 'Chosen by CRPS')]
CF = [('CF_none_g1', 'No treatment, $\\gamma=1$'), ('CF_none_g2', 'No treatment, $\\gamma=2$'),
      ('CF_t1first_g1', 'Treatment 1 first, $\\gamma=1$'), ('CF_t1first_g2', 'Treatment 1 first, $\\gamma=2$')]
PN = [('PN_none_g0.5', 'No treatment, $\\gamma=0.5$'), ('PN_none_g1', 'No treatment, $\\gamma=1$'),
      ('PN_none_g2', 'No treatment, $\\gamma=2$'), ('PN_none_g3', 'No treatment, $\\gamma=3$'),
      ('PN_t1first_g1', 'Treatment 1 first, $\\gamma=1$'), ('PN_t1first_g2', 'Treatment 1 first, $\\gamma=2$')]
x = t1.set_index(['set_name', 'K', 'method'])


def cv(s, K, m):
    return float(x.loc[(s, K, m), 'cov'])


def wr(s, K, m):
    return float(x.loc[(s, K, m), 'width']) / float(x.loc[(s, K, 'oracle'), 'width'])


def g(m):
    return f'gcomp_{m}'


def d(m):
    return f'dr_{m}_trunc'


assert all(int(x.loc[(s, K, d('tr')), 'reps']) == 100 for s, _ in CF + PN for K in range(1, 7))
# main-text table: means over the four confirmation settings
SHORT = {'h1': 'Linear, 1 h', 'tr': 'Linear, 3 h', 'tr2': 'Linear, 12 h', 'r12nx': 'Linear, 12 h, no $X$',
         'gbm': 'Boosted trees', 'sel5': 'Chosen by CRPS'}
raw = pd.read_csv(os.path.join(X1, '..', 'x1_raw.csv.gz'))
raw = raw[raw.t0 == 18]


def dev(m):   # typical deviation of one repetition from 0.90, mean over the 24 settings and horizons
    v = raw[raw.method == m].groupby(['target', 'gamma', 'K']).coverage.apply(lambda c: np.sqrt(((c - 0.9) ** 2).mean()))
    assert len(v) == 24
    return v.mean()


lines = []
for m, lab in MODELS:
    lab = SHORT[m]
    c = [np.mean([cv(s, K, f(m)) for s, _ in CF]) for K in (3, 6) for f in (g, d)]
    w = [np.mean([wr(s, 3, f(m)) for s, _ in CF]) for f in (g, d)]
    s = [dev(g(m)), dev(d(m)), dev(d(m) + '_b')]
    lines.append(f'{lab} & ' + ' & '.join(f3(v) for v in c) + ' & ' + ' & '.join(f'{v:.2f}' for v in w) + ' & '
                 + ' & '.join(f3(v) for v in s) + '\\\\')
open(f'{OUT}/tabs/tab_multiverse.tex', 'w').write('\n'.join(lines) + '\n')
# appendix: every confirmation setting, K = 1..6
lines = []
for s, slab in CF:
    lines.append(f'\\multicolumn{{13}}{{l}}{{\\emph{{{slab}}}}}\\\\')
    for m, lab in MODELS:
        lines.append(f'{lab} & ' + ' & '.join(f3(cv(s, K, g(m))) for K in range(1, 7)) + ' & '
                     + ' & '.join(f3(cv(s, K, d(m))) for K in range(1, 7)) + '\\\\')
open(f'{OUT}/tabs/tab_app_multiverse.tex', 'w').write('\n'.join(lines) + '\n')
# appendix: exploratory settings, range over the five models at K = 3 and K = 6
M5 = [m for m, _ in MODELS[:5]]
lines = []
for s, slab in PN:
    cells = []
    for K in (3, 6):
        for f in (g, d):
            v = [cv(s, K, f(m)) for m in M5]
            cells.append(f'{min(v):.3f}--{max(v):.3f}')
    lines.append(f'{slab} & ' + ' & '.join(cells) + '\\\\')
open(f'{OUT}/tabs/tab_app_multiverse_pn.tex', 'w').write('\n'.join(lines) + '\n')
# numbers for the text
cf_g24 = [cv(s, K, g(m)) for s, _ in CF for K in (2, 3, 4) for m in M5]
cf_d14 = [cv(s, K, d(m)) for s, _ in CF for K in range(1, 5) for m in M5]
spread_d14 = max(max(cv(s, K, d(m)) for m in M5) - min(cv(s, K, d(m)) for m in M5) for s, _ in CF for K in range(1, 5))
spread_g14 = max(max(cv(s, K, g(m)) for m in M5) - min(cv(s, K, g(m)) for m in M5) for s, _ in CF for K in range(1, 5))
wg = [wr(s, K, g(m)) for s, _ in CF for K in range(1, 5) for m in M5]
wd = [wr(s, K, d(m)) for s, _ in CF for K in range(1, 5) for m in M5]
F['mvGcMax'] = f3(max(cf_g24)); F['mvGcSpreadMax'] = f3(spread_g14)
F['mvGcWidthMax'] = f'{100 * (max(wg) - 1):.0f}'
F['mvDrMin'] = f3(min(cf_d14)); F['mvDrMax'] = f3(max(cf_d14)); F['mvDrSpreadMax'] = f3(spread_d14)
F['mvDrWidthDev'] = f'{100 * max(abs(v - 1) for v in wd):.0f}'
F['mvDrWorstSixMin'] = f3(min(min(cv(s, 6, d(m)) for m in M5) for s, _ in CF))
F['mvDrWorstSixMax'] = f3(max(min(cv(s, 6, d(m)) for m in M5) for s, _ in CF))
F['mvGcWorstSixMin'] = f3(min(min(cv(s, 6, g(m)) for m in M5) for s, _ in CF))
F['mvGcWorstSixMax'] = f3(max(min(cv(s, 6, g(m)) for m in M5) for s, _ in CF))
F['mvSelGcOver'] = f3(max(cv(s, K, g('sel5')) for s, _ in CF for K in range(1, 7)) - 0.9)
ch = pd.read_csv(f'{X1}/x1_sel5_choice.csv').set_index('set_name')
share = [100 * ch.loc[s, 'gbm'] / ch.loc[s].sum() for s, _ in CF]
F['mvSelGbmMin'] = f'{min(share):.0f}'; F['mvSelGbmMax'] = f'{max(share):.0f}'
mt = pd.read_csv(f'{X1}/x1_models.csv')
p = mt[mt.setting.str.startswith('CF_')]
gc, dr = p[p.family == 'gcomp'].set_index(['setting', 'K']), p[p.family == 'dr_trunc'].set_index(['setting', 'K'])
F['mvMOneMin'] = f3(dr[dr.index.get_level_values('K') <= 3].worst.min())
F['mvMTwoCells'] = str(int((dr.spread < gc.spread).sum())); F['mvCells'] = str(len(dr))
F['mvMThreeCells'] = str(int((dr.worst_dev < gc.worst_dev).sum())); F['mvMThreeDr'] = f3(dr.worst_dev.mean()); F['mvMThreeGc'] = f3(gc.worst_dev.mean())
q = mt[mt.setting.str.startswith('PN_')]
gq, dq = q[q.family == 'gcomp'].set_index(['setting', 'K']), q[q.family == 'dr_trunc'].set_index(['setting', 'K'])
F['mvPnCells'] = str(len(dq)); F['mvPnSpreadCells'] = str(int((dq.spread < gq.spread).sum()))
F['mvPnDrWorstMin'] = f3(dq.worst.min())
sel = t1[t1.set_name.str.startswith('CF_') & (t1.method.isin([g(m) for m in M5] + [d(m) for m in M5]))]
F['mvMaxSE'] = f3(sel.cov_se.max())

# =================================================================================================== X2
t2 = pd.read_csv(f'{X2}/x2_summary.csv')
y = t2.set_index(['setting', 'n', 'K', 'method'])
SET = [('A_none', 'A, none'), ('A_radio1', 'A, radio first'), ('B_none', 'B, none'), ('B_radio1', 'B, radio first')]
NS = {'A_none': [5000, 10000, 20000, 40000, 80000, 160000], 'A_radio1': [5000, 10000, 20000, 40000, 80000, 160000],
      'B_none': [10000, 20000, 40000, 80000, 160000], 'B_radio1': [10000, 20000, 40000, 80000, 160000]}
KS = {'A_none': 5, 'A_radio1': 5, 'B_none': 5, 'B_radio1': 4}   # B, radio first: K = 5 has too few followers at n = 10,000
METH = [('gcomp_hist', 'g-comp., 10-day'), ('dr_hist_trunc', 'DR, default $L$, 10-day'), ('dr_hist_trunc_b', 'DR, bound $L$, 10-day'),
        ('gcomp_sim', 'g-comp., 1-day'), ('dr_sim_trunc', 'DR, default $L$, 1-day'), ('dr_sim_trunc_b', 'DR, bound $L$, 1-day')]
ALLN = [5000, 10000, 20000, 40000, 80000, 160000]


def c2(s, n, K, m, col='cov'):
    return float(y.loc[(s, n, K, m), col])


lines = []
for s, lab in SET:
    K = KS[s]
    lines.append(f'\\multicolumn{{7}}{{l}}{{\\emph{{{lab}, $K={K}$}}}}\\\\')
    for m, ml in METH:
        lines.append(f'{ml} & ' + ' & '.join(f3(c2(s, n, K, m)) if n in NS[s] else '--' for n in ALLN) + '\\\\')
    lines.append('Whole line, DR default $L$, 10-day & ' + ' & '.join(
        f"{int(c2(s, n, K, 'dr_hist_trunc', 'flag2'))}" if n in NS[s] else '--' for n in ALLN) + '\\\\')
open(f'{OUT}/tabs/tab_app_nscale.tex', 'w').write('\n'.join(lines) + '\n')
sp = pd.read_csv(f'{X2}/x2_sampling.csv').set_index(['setting', 'n', 'K'])
ba = pd.read_csv(f'{X2}/x2_boundaware.csv')
bah = ba[ba.which == 'hist'].set_index(['setting', 'n', 'K'])
lines = []
for s, lab in SET:
    for K in (1, 3, 5):
        if s == 'B_radio1' and K == 5:
            K = 4
        sv = [f"{sp.loc[(s, n, K), 's']:.3f}" if (s, n, K) in sp.index and not np.isnan(sp.loc[(s, n, K), 's']) else '--' for n in ALLN]
        lv = [f"{bah.loc[(s, n, K), 'L_hat']:.0f}" if (s, n, K) in bah.index else '--' for n in ALLN]
        L0 = sp.loc[[(s, n, K) for n in NS[s] if (s, n, K) in sp.index], 'L']
        lr = f'{L0.min():.3g}' if f'{L0.min():.3g}' == f'{L0.max():.3g}' else f'{L0.min():.3g}--{L0.max():.3g}'
        lines.append(f'{lab} & {K} & ' + ' & '.join(sv) + f' & {lr} & '
                     + ' & '.join(lv) + '\\\\')
open(f'{OUT}/tabs/tab_app_nscale_s.tex', 'w').write('\n'.join(lines) + '\n')
mn = pd.read_csv(f'{X2}/x2_minimal_n.csv').set_index(['setting', 'K'])
F['nsArOneDay'] = f"{c2('A_radio1', 5000, 5, 'dr_sim_trunc_b'):.3f}"; F['nsArOneDayBig'] = f"{c2('A_radio1', 160000, 5, 'dr_sim_trunc_b'):.3f}"
F['nsArTen'] = f"{c2('A_radio1', 5000, 5, 'dr_hist_trunc_b'):.3f}"; F['nsArTenBig'] = f"{c2('A_radio1', 160000, 5, 'dr_hist_trunc_b'):.3f}"
F['nsBnDef'] = f"{c2('B_none', 10000, 5, 'dr_sim_trunc'):.3f}"; F['nsBnDefBig'] = f"{c2('B_none', 160000, 5, 'dr_sim_trunc'):.3f}"
F['nsBnBa'] = f"{c2('B_none', 10000, 5, 'dr_sim_trunc_b'):.3f}"; F['nsBnBaBig'] = f"{c2('B_none', 160000, 5, 'dr_sim_trunc_b'):.3f}"
F['nsBnSBig'] = f"{sp.loc[('B_none', 160000, 5), 's']:.3f}"
F['nsBnLBig'] = f"{bah.loc[('B_none', 160000, 5), 'L_hat']:.0f}"; F['nsBnLSmall'] = f"{bah.loc[('B_none', 10000, 5), 'L_hat']:.1f}"
F['nsBnLdef'] = f"{sp.loc[('B_none', 160000, 5), 'L']:.0f}"
F['nsArMinN'] = f"{int(mn.loc[('A_radio1', 1), 'smallest_n_with_median_s_le_005']):,}".replace(',', '{,}')
F['nsArMinNfive'] = f"{int(mn.loc[('A_radio1', 5), 'smallest_n_with_median_s_le_005']):,}".replace(',', '{,}')
F['nsBnMinNthree'] = f"{int(mn.loc[('B_none', 3), 'smallest_n_with_median_s_le_005']):,}".replace(',', '{,}')
F['nsBnMinNfour'] = f"{int(mn.loc[('B_none', 4), 'smallest_n_with_median_s_le_005']):,}".replace(',', '{,}')
dh = [c2(s, n, KS[s], 'dr_hist_trunc') for s, _ in SET for n in NS[s]]
F['nsDefMin'] = f3(min(dh)); F['nsDefMax'] = f3(max(dh))
dh2 = [c2(s, n, KS[s], 'dr_hist_trunc') for s, _ in SET[:3] for n in NS[s]]
F['nsDefMaxNoBr'] = f3(max(dh2))
F['nsBrDef'] = ', '.join(f3(c2('B_radio1', n, 4, 'dr_hist_trunc')) for n in NS['B_radio1'])
F['nsWholeSmall'] = str(int(c2('B_radio1', 10000, 4, 'dr_hist_trunc', 'flag2')))
F['nsWholeBig'] = str(int(c2('B_radio1', 160000, 4, 'dr_hist_trunc', 'flag2')))
sel2 = t2[t2.method.isin([m for m, _ in METH])]
F['nsMaxSE'] = f'{np.ceil(sel2.cov_se.max() * 1000 - 1e-9) / 1000:.3f}'   # rounded up

# figure: (a) sampling term at the default level, (b) policy A radiotherapy first, (c) policy B no treatment, K = 5
# (2026-12-24) redrawn at the text width of the journal, with the colours and markers of Figure 1
plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5,
                     'axes.titlelocation': 'left', 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 8, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
fig = plt.figure(figsize=(4.57, 2.95)); a0 = fig.add_axes([.105, .47, .25, .43]); a1 = fig.add_axes([.485, .47, .235, .43])
ax = [a0, a1, fig.add_axes([.76, .47, .235, .43], sharey=a1)]
for (s, lab), (mk, gr) in zip(SET, [('o', '0.0'), ('s', '0.35'), ('^', '0.55'), ('D', '0.55')]):
    K = KS[s]
    ns = [n for n in NS[s] if not np.isnan(sp.loc[(s, n, K), 's'])]
    vs = [sp.loc[(s, n, K), 's'] for n in ns]
    ax[0].plot(ns, vs, color=gr, marker=mk, ms=3.2, lw=1.0, mfc='white' if mk == 'D' else gr, label=f'{lab}, $K={K}$')
ax[0].axhline(0.05, color='k', lw=0.6, ls=(0, (4, 3)))
ax[0].set_xscale('log'); ax[0].set_yscale('log'); ax[0].set_xlim(4000, 2.0e5); ax[0].set_ylabel('Sampling term $s_n$')
ax[0].set_yticks([.01, .1]); ax[0].set_yticklabels(['0.01', '0.1']); ax[0].set_title('(a) Default level')
ST = [('gcomp', 'g-computation', '#D55E00', 'D', 3.6), ('dr_{}_trunc', 'DR, default $L$', '#0072B2', 'o', 3.2), ('dr_{}_trunc_b', 'DR, bound-aware $L$', '0.25', '^', 3.4)]
for k, (s, title) in enumerate([('A_radio1', '(b) A, radio first'), ('B_none', '(c) B, none')], 1):
    for mdl, ls in (('hist', '-'), ('sim', (0, (3, 1.5)))):
        for pat, lab, col, mk, ms in ST:
            m = f'gcomp_{mdl}' if pat == 'gcomp' else pat.format(mdl)
            ax[k].plot(NS[s], [c2(s, n, 5, m) for n in NS[s]], color=col, ls=ls, marker=mk, ms=ms, lw=1.2, mfc='white' if mk == 'D' else col,
                       label=lab if mdl == 'hist' else None, zorder=5 if mk == 'o' else 4)
    ax[k].axhline(0.9, color='k', lw=0.6, ls=(0, (4, 3)), zorder=1)
    ax[k].set_xscale('log'); ax[k].set_xlim(3800, 2.1e5); ax[k].set_title(title)
for a in ax:
    a.set_xticks([1e4, 1e5]); a.set_xticklabels(['10k', '100k']); a.minorticks_off(); a.set_xlabel('$n$')
ax[1].set_ylabel('Coverage'); ax[1].set_ylim(0.78, 0.92); ax[1].set_yticks([.8, .84, .88, .92]); ax[2].tick_params(labelleft=False)
h, l = ax[1].get_legend_handles_labels()
h += [plt.Line2D([], [], color='0.3', ls='-'), plt.Line2D([], [], color='0.3', ls=(0, (3, 1.5)))]
l += ['Ten-day outcome model', 'One-day outcome model']
ax[0].legend(loc='upper left', bbox_to_anchor=(-0.42, -0.36), handlelength=2.0, borderaxespad=0)
ax[1].legend(h, l, loc='upper left', bbox_to_anchor=(-0.05, -0.36), handlelength=2.8, borderaxespad=0)
fig.savefig(f'{OUT}/figs/fig_nscale.pdf', bbox_inches='tight', pad_inches=0.02)
plt.close(fig)

with open(f'{OUT}/tabs/extra_facts.tex', 'w') as fh:
    for k, v in F.items():
        fh.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
for k, v in F.items():
    print(k, v)
