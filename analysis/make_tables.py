"""make_tables.py -- LaTeX tables and figures of the paper from the aggregated results (numbers are never typed by hand).
inputs : tumour summary (experiments/main/results/summary_main_20261219.csv) and the raw PhysioNet files
outputs: tabs/*.tex, figs/*.pdf
"""
import csv, glob, math, os, sys
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TUM = sys.argv[1]          # summary_main_20261219.csv
PN_MAIN = sys.argv[2]      # directory with PN_*.csv (exploratory)
PN_CONF = sys.argv[3]      # directory with CF_*.csv (pre-specified confirmation)
OUT = sys.argv[4]
os.makedirs(f'{OUT}/tabs', exist_ok=True); os.makedirs(f'{OUT}/figs', exist_ok=True)
rows = list(csv.DictReader(open(TUM)))

def tum(pol, t, K, m, mu='ols', seed=None, gamma=None, n=None):
    r = [x for x in rows if x['policy'] == pol and x['target'] == t and x['mu_model'] == mu and x['K'] == str(K)
         and x['method'] == m and (seed is None or x['seed'] == seed) and (gamma is None or x['gamma'] == gamma)
         and (n is None or x['n'] == n)]
    assert len(r) == 1, (pol, t, K, m, mu, seed, gamma, n, len(r))
    return r[0]

def f3(x): return f'{float(x):.3f}'
def f2(x): return f'{float(x):.2f}'

# ---------------- Table 1: tumour, policy B, no treatment, K = 1..5 ----------------
T1 = [('Split conformal on followers', 'naive'), ('Baseline weighting (COPP-type)', 'baseW'),
      ("Path IPW (H\\'ajek)", 'ipw'), ('Path WCP, estimated weights, capped', 'wcp_capB'),
      ('Path WCP, true weights$^\\dagger$', 'wcp_oracle'), ('g-computation', 'gcomp_hist'),
      ('Doubly robust, $L=\\infty$', 'dr_hist'), ('Doubly robust, truncated (ours)', 'dr_hist_trunc')]
def sd5(m):   # standard deviation of the coverage between repetitions at K = 5
    v = [float(r['coverage']) for r in csv.DictReader(open(os.path.join(os.path.dirname(TUM), 'raw', 'E1_B_none.csv')))
         if r['K'] == '5' and r['method'] == m]
    mu = sum(v) / len(v)
    return f'{math.sqrt(sum((a - mu) ** 2 for a in v) / (len(v) - 1)):.3f}'
lines = []
for lab, m in T1:
    cells = [f3(tum('1', 'none', K, m, seed='2702')['coverage']) for K in range(1, 6)]
    r5 = tum('1', 'none', 5, m, seed='2702')
    w = '--' if r5['width_cm'] == 'nan' else f2(r5['width_cm'])
    inf = float(r5['frac_inf'])
    lines.append(f"{lab} & " + ' & '.join(cells) + f" & {sd5(m)} & {w} & {100 * inf:.0f}\\\\")
o5 = tum('1', 'none', 5, 'oracle', seed='2702')
lines.append('\\midrule')
lines.append(f"Oracle quantile (width only) & & & & & & & {f2(o5['width_cm'])} & \\\\")
ess = [tum('1', 'none', K, 'oracle', seed='2702')['ess_true'] for K in range(1, 6)]
open(f'{OUT}/tabs/tab_tumour_main.tex', 'w').write('\n'.join(lines) + '\n')
open(f'{OUT}/tabs/tumour_ess.tex', 'w').write(', '.join(f'{float(e):.0f}' for e in ess))

# ---------------- Table 2: misspecification (K = 5 for tumour) ----------------
# (2026-12-24) all four rows use the truncated calibration, as the caption says; the truncated version with the wrong policy model comes
# from a rerun of the same 100 repetitions (results/tumour/badpi_trunc/E1_B_none.csv, all other rows identical to the published run)
_bp = [float(r['coverage']) for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(TUM)), 'badpi_trunc', 'E1_B_none.csv')))
       if r['K'] == '5' and r['method'] == 'dr_hist_badpi_trunc']
assert len(_bp) == 100
mis = [('A, none', 'outcome (1-day)', 'g-comp.', tum('0', 'none', 5, 'gcomp_sim', seed='2701'), tum('0', 'none', 5, 'dr_sim_trunc', seed='2701')),
       ('A, radio first', 'outcome (history)', 'g-comp.', tum('0', 'radio1', 5, 'gcomp_hist', seed='2701'), tum('0', 'radio1', 5, 'dr_hist_trunc', seed='2701')),
       ('B, none', 'policy (no growth)', 'path IPW', tum('1', 'none', 5, 'ipw_badpi', seed='2702'), {'coverage': sum(_bp) / 100}),
       ('B, none', 'outcome (1-day)', 'g-comp.', tum('1', 'none', 5, 'gcomp_sim', seed='2702'), tum('1', 'none', 5, 'dr_sim_trunc', seed='2702'))]
lines = [f"{a} & {b} & {c} & {f3(s['coverage'])} & {f3(d['coverage'])}\\\\" for a, b, c, s, d in mis]
open(f'{OUT}/tabs/tab_misspec.tex', 'w').write('\n'.join(lines) + '\n')

# ---------------- Figure 1: (a) coverage vs K, (b) coverage at K = 5 vs kappa ----------------
plt.rcParams.update({'font.size': 8, 'font.family': 'serif'})
fig, ax = plt.subplots(1, 2, figsize=(6.75, 2.5))
ser = [('naive', 'Split conformal (followers)', '0.75', ':'), ('baseW', 'Baseline weighting', '0.45', '--'),
       ('ipw', 'Path IPW', '0.6', '-.'), ('dr_hist_trunc', 'DR, truncated (ours)', 'C0', '-')]
for m, lab, c, ls in ser:
    ax[0].plot(range(1, 6), [float(tum('1', 'none', K, m, seed='2702')['coverage']) for K in range(1, 6)],
               ls=ls, color=c, marker='o', ms=3, lw=1.5 if m == 'dr_hist_trunc' else 1.1, label=lab)
ax[0].axhline(0.9, color='k', lw=0.6, ls=(0, (4, 3))); ax[0].set_xlabel('horizon $K$ (days)'); ax[0].set_ylabel('coverage')
ax[0].set_xticks(range(1, 6)); ax[0].set_ylim(0.55, 0.95); ax[0].set_title('(a) policy B, $\\kappa=20$', fontsize=8)
kap = [('5.00', '0.115', '2711'), ('10.00', '0.052', '2712'), ('20.00', '0.030', '2702'), ('40.00', '0.025', '2714'), ('80.00', '0.025', '2715')]
for m, lab, c, ls in ser[1:]:
    ys = [float(tum('1', 'none', 5, m, seed=s, gamma=g)['coverage']) for g, _, s in kap]
    ax[1].plot([float(g) for g, _, _ in kap], ys, ls=ls, color=c, marker='o', ms=3, lw=1.5 if m == 'dr_hist_trunc' else 1.1, label=lab)
ax[1].axhline(0.9, color='k', lw=0.6, ls=(0, (4, 3))); ax[1].set_xscale('log', base=2); ax[1].set_xticks([5, 10, 20, 40, 80])
ax[1].set_xticklabels(['5', '10', '20', '40', '80']); ax[1].set_xlabel('confounding strength $\\kappa$'); ax[1].set_ylim(0.4, 0.95)
ax[1].set_title('(b) $K=5$', fontsize=8)
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(f'{OUT}/figs/fig_tumour.pdf'); plt.close(fig)

# ---------------- PhysioNet tables ----------------
def pn(dirn, cfg, K, m, col='coverage'):
    v = [float(r[col]) for r in csv.DictReader(open(f'{dirn}/{cfg}.csv')) if r['K'] == str(K) and r['method'] == m and r[col] != 'nan']
    mu = sum(v) / len(v); se = math.sqrt(sum((a - mu) ** 2 for a in v) / (len(v) - 1) / len(v))
    return mu, se, len(v)
def low(dirn, cfg, K, m):   # share of repetitions with a coverage below 0.88, in per cent
    v = [float(r['coverage']) for r in csv.DictReader(open(f'{dirn}/{cfg}.csv')) if r['K'] == str(K) and r['method'] == m]
    return f'{100 * sum(a < 0.88 for a in v) / len(v):.0f}'
lines = []
for g, cfg in [('0.5', 'PN_none_g05'), ('1', 'PN_none_g1'), ('2', 'PN_none_g2'), ('3', 'PN_none_g3')]:
    c = [f'{pn(PN_MAIN, cfg, 6, m)[0]:.3f}' for m in ('baseW', 'ipw', 'gcomp_tr2', 'dr_tr2', 'dr_tr2_trunc', 'wcp_oracle')]
    inf = pn(PN_MAIN, cfg, 6, 'wcp_oracle', 'frac_inf')[0]; ess = pn(PN_MAIN, cfg, 6, 'oracle', 'ess_true')[0]
    lines.append(f"No treatment, $\\gamma={g}$ & {c[0]} & {c[1]} & {c[2]} & {c[3]} & {c[4]} & {low(PN_MAIN, cfg, 6, 'gcomp_tr2')} & {low(PN_MAIN, cfg, 6, 'dr_tr2_trunc')} & {c[5]} ({100 * inf:.0f}\\%) & {ess:.0f}\\\\")
open(f'{OUT}/tabs/tab_pn_explore.tex', 'w').write('\n'.join(lines) + '\n')
lines = []
for lab, cfg in [('No treatment, $\\gamma=1$', 'CF_none_g1'), ('No treatment, $\\gamma=2$', 'CF_none_g2'),
                 ('Treatment 1 first, $\\gamma=1$', 'CF_t1first_g1'), ('Treatment 1 first, $\\gamma=2$', 'CF_t1first_g2')]:
    c = [f'{pn(PN_CONF, cfg, 6, m)[0]:.3f}' for m in ('baseW', 'ipw', 'gcomp_sel', 'dr_sel', 'dr_sel_trunc', 'wcp_oracle')]
    inf = pn(PN_CONF, cfg, 6, 'wcp_oracle', 'frac_inf')[0]; ess = pn(PN_CONF, cfg, 6, 'oracle', 'ess_true')[0]
    mn = min(pn(PN_CONF, cfg, K, 'dr_sel_trunc')[0] for K in range(1, 7))
    lines.append(f"{lab} & {c[0]} & {c[1]} & {c[2]} & {c[3]} & {c[4]} & {low(PN_CONF, cfg, 6, 'gcomp_sel')} & {low(PN_CONF, cfg, 6, 'dr_sel_trunc')} & {c[5]} ({100 * inf:.0f}\\%) & {ess:.0f}\\\\")
open(f'{OUT}/tabs/tab_pn_confirm.tex', 'w').write('\n'.join(lines) + '\n')
# minimum over K of the proposed method in each confirmation setting (for the text)
mins = {cfg: min(pn(PN_CONF, cfg, K, 'dr_sel_trunc')[0] for K in range(1, 7)) for cfg in ('CF_none_g1', 'CF_none_g2', 'CF_t1first_g1', 'CF_t1first_g2')}
se_hard = pn(PN_CONF, 'CF_t1first_g2', 6, 'dr_sel_trunc')[1]
sel = {cfg: pn(PN_CONF, cfg, 1, 'sel_is_tr2')[0] for cfg in mins}
open(f'{OUT}/tabs/pn_confirm_facts.txt', 'w').write(f'min over K: {mins}\nse hardest K=6: {se_hard:.4f}\nshare tr2 chosen: {sel}\n')

# ---------------- Appendix table: point predictors (K = 4) ----------------
lines = []
for pol, t, lab in [('0', 'none', 'A, none'), ('0', 'radio1', 'A, radio first'), ('1', 'none', 'B, none'), ('1', 'radio1', 'B, radio first')]:
    for mu, ml in [('ols', 'linear'), ('ct', 'CT (volume)'), ('ctlog', 'CT (log volume)')]:
        p = tum(pol, t, 4, 'dr_hist_trunc', mu=mu, seed='2701' if pol == '0' else '2702')
        b = tum(pol, t, 4, 'baseW', mu=mu, seed='2701' if pol == '0' else '2702')
        lines.append(f"{lab} & {ml} & {f2(p['mu_rmse_cf'])} & {f3(p['coverage'])} & {f2(p['width_cm'])} & {f3(b['coverage'])}\\\\")
open(f'{OUT}/tabs/tab_predictors.tex', 'w').write('\n'.join(lines) + '\n')
print('ok')

# ---------------- Appendix table: truncation level rounded down to the grid 2^(j/4) (optional 5th argument) ----------------
if len(sys.argv) > 5:
    rc = list(csv.DictReader(open(sys.argv[5])))   # rounding_comparison.csv from roundL/compare.py
    def rrow(src, setting, base):
        rs = [r for r in rc if r['src'] == src and r['setting'] == setting and r['base'] == base]
        return max(rs, key=lambda r: int(r['K']))   # largest horizon available
    lines = []
    spec = [('tumour', 'E1_A_none', 'dr_hist_trunc', 'Tumour, A, none'), ('tumour', 'E1_A_radio1', 'dr_hist_trunc', 'Tumour, A, radio first'),
            ('tumour', 'E1_B_none', 'dr_hist_trunc', 'Tumour, B, none'), ('tumour', 'E1_B_radio1', 'dr_hist_trunc', 'Tumour, B, radio first'),
            ('tumour', 'E2_B_none_k5', 'dr_hist_trunc', 'Tumour, B, $\\kappa=5$'), ('tumour', 'E2_B_none_k10', 'dr_hist_trunc', 'Tumour, B, $\\kappa=10$'),
            ('tumour', 'E2_B_none_k40', 'dr_hist_trunc', 'Tumour, B, $\\kappa=40$'), ('tumour', 'E2_B_none_k80', 'dr_hist_trunc', 'Tumour, B, $\\kappa=80$'),
            ('pn_explore', 'PN_none_g05', 'dr_tr2_trunc', 'Intensive care, exploratory, none, $\\gamma=0.5$'),
            ('pn_explore', 'PN_none_g1', 'dr_tr2_trunc', 'Intensive care, exploratory, none, $\\gamma=1$'),
            ('pn_explore', 'PN_none_g2', 'dr_tr2_trunc', 'Intensive care, exploratory, none, $\\gamma=2$'),
            ('pn_explore', 'PN_none_g3', 'dr_tr2_trunc', 'Intensive care, exploratory, none, $\\gamma=3$'),
            ('pn_explore', 'PN_t1first_g1', 'dr_tr2_trunc', 'Intensive care, exploratory, treatment 1 first, $\\gamma=1$'),
            ('pn_explore', 'PN_t1first_g2', 'dr_tr2_trunc', 'Intensive care, exploratory, treatment 1 first, $\\gamma=2$'),
            ('pn_confirm', 'CF_none_g1', 'dr_sel_trunc', 'Intensive care, confirmation, none, $\\gamma=1$'),
            ('pn_confirm', 'CF_none_g2', 'dr_sel_trunc', 'Intensive care, confirmation, none, $\\gamma=2$'),
            ('pn_confirm', 'CF_t1first_g1', 'dr_sel_trunc', 'Intensive care, confirmation, treatment 1 first, $\\gamma=1$'),
            ('pn_confirm', 'CF_t1first_g2', 'dr_sel_trunc', 'Intensive care, confirmation, treatment 1 first, $\\gamma=2$')]
    allr = [r for r in rc if (r['src'], r['base']) in {('tumour', 'dr_hist_trunc'), ('pn_explore', 'dr_tr2_trunc'), ('pn_confirm', 'dr_sel_trunc')}]
    for src, st, base, lab in spec:
        r = rrow(src, st, base)
        lines.append(f"{lab} & {r['K']} & {f3(r['cov_base'])} & {f3(r['cov_round'])} & {float(r['diff_maxabs']):.3f}\\\\")
    open(f'{OUT}/tabs/tab_rounding.tex', 'w').write('\n'.join(lines) + '\n')
    mx_mean = max(abs(float(r['diff_mean'])) for r in allr); mx_rep = max(float(r['diff_maxabs']) for r in allr)
    open(f'{OUT}/tabs/rounding_facts.tex', 'w').write(f'\\newcommand{{\\roundMaxMean}}{{{mx_mean:.3f}}}\\newcommand{{\\roundMaxRep}}{{{mx_rep:.3f}}}\n')
    print('rounding table ok', mx_mean, mx_rep)

# ---------------- Appendix table: sampling term of Theorem 2 at the levels of the runs (optional 6th argument) ----------------
if len(sys.argv) > 6:
    stt = list(csv.DictReader(open(sys.argv[6])))   # sampling_terms.csv from bound_eval/eval_terms.py
    order = []
    for r in stt:
        if r['setting'] not in order: order.append(r['setting'])
    lines = []
    for sname in order:
        rs = {int(r['K']): r for r in stt if r['setting'] == sname}
        cells = [f"{float(rs[K]['s']):.2f}" if K in rs else '--' for K in range(1, 7)]
        lines.append(f"{sname} & {rs[1]['n']} & " + ' & '.join(cells) + '\\\\')
    open(f'{OUT}/tabs/tab_sampling.tex', 'w').write('\n'.join(lines) + '\n')
    sv = [float(r['s']) for r in stt]; hv = [float(r['H']) for r in stt]; ratio = [float(r['H']) / float(r['B']) for r in stt]
    open(f'{OUT}/tabs/sampling_facts.tex', 'w').write(
        f"\\newcommand{{\\sampMin}}{{{min(sv):.2f}}}\\newcommand{{\\sampMax}}{{{max(sv):.2f}}}"
        f"\\newcommand{{\\hoefMin}}{{{min(hv):.2f}}}\\newcommand{{\\hoefMax}}{{{max(hv):.0f}}}"
        f"\\newcommand{{\\ratioMin}}{{{min(ratio):.0f}}}\\newcommand{{\\ratioMax}}{{{max(ratio):.0f}}}\n")
    print('sampling table ok', min(sv), max(sv), min(ratio), max(ratio))

# ---------------- Appendix table: bound-aware truncation level (optional 7th argument) ----------------
if len(sys.argv) > 7:
    ba = list(csv.DictReader(open(sys.argv[7])))   # bound_aware_results.csv from ba_eval/analyze_ba.py
    def last(src, setting):
        rs = [r for r in ba if r['src'] == src and r['setting'] == setting]
        return max(rs, key=lambda r: int(r['K']))
    spec = [('tumour', 'E1_A_none', 'hist', 'Tumour, A, none', 'history'), ('tumour', 'E1_B_none', 'hist', 'Tumour, B, none', 'history'),
            ('tumour', 'E1_A_radio1', 'hist', 'Tumour, A, radio first', 'history'), ('tumour', 'E1_B_radio1', 'hist', 'Tumour, B, radio first', 'history'),
            ('tumour', 'E1_A_none', 'sim', 'Tumour, A, none', 'one day'), ('tumour', 'E1_B_none', 'sim', 'Tumour, B, none', 'one day'),
            ('pn_confirm', 'CF_none_g1', 'sel', 'Intensive care, none, $\\gamma=1$', 'selected'),
            ('pn_confirm', 'CF_none_g2', 'sel', 'Intensive care, none, $\\gamma=2$', 'selected'),
            ('pn_confirm', 'CF_t1first_g1', 'sel', 'Intensive care, treatment 1 first, $\\gamma=1$', 'selected'),
            ('pn_confirm', 'CF_t1first_g2', 'sel', 'Intensive care, treatment 1 first, $\\gamma=2$', 'selected')]
    lines = []; ses = []
    for src, st_, mdl, lab, mlab in spec:
        r = last(src, st_)
        if src == 'tumour':
            g, d, b, Lb = f'gcomp_{mdl}', f'dr_{mdl}_trunc', f'dr_{mdl}_trunc_b', f'L_{mdl}'
        else:
            g, d, b, Lb = 'gcomp_sel', 'dr_sel_trunc', 'dr_sel_trunc_b', 'L_dr_sel_trunc_b'
        ses.append(float(r[b + '_se']))
        lines.append(f"{lab} & {mlab} & {r['K']} & {f3(r[g])} & {f3(r[d])} & {f3(r[b])} & {float(r['L_q99']):.0f} & {float(r[Lb]):.1f}\\\\")
    open(f'{OUT}/tabs/tab_boundaware.tex', 'w').write('\n'.join(lines) + '\n')
    feas = all(float(v) == 1.0 for r in ba for k, v in r.items() if k.startswith('feas_') and v not in ('',))
    bp = last('tumour', 'E1_B_none')
    open(f'{OUT}/tabs/boundaware_facts.tex', 'w').write(
        f"\\newcommand{{\\baMaxSE}}{{{max(ses):.3f}}}\\newcommand{{\\baAllFeasible}}{{{'every' if feas else 'not every'}}}"
        f"\\newcommand{{\\baBadpiIPW}}{{{f3(bp['ipw_badpi'])}}}\\newcommand{{\\baBadpiDR}}{{{f3(bp['dr_hist_badpi'])}}}\\newcommand{{\\baBadpiB}}{{{f3(bp['dr_hist_badpi_trunc_b'])}}}\n")
    print('bound-aware table ok', max(ses), feas)
