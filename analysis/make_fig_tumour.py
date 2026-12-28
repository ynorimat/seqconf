"""make_fig_tumour.py SUMMARY.csv OUT.pdf -- Figure 1 (journal version): tumour benchmark, coverage of the counterfactual outcome."""
import sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
S = pd.read_csv(sys.argv[1])
def g(pol, K, m, seed):
    x = S[(S.policy == pol) & (S.target == "none") & (S.K == K) & (S.method == m) & (S.mu_model == "ols") & (S.seed == seed)]
    assert len(x) == 1; return float(x.iloc[0].coverage)
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "axes.titlelocation": "left",
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
Ks = [1, 2, 3, 4, 5]; kap = [(5, 2711), (10, 2712), (20, 2702), (40, 2714), (80, 2715)]; kx = [k for k, _ in kap]
ST = {"naive": ("Split conformal (followers)", "#9A9A9A", ":", "v"), "baseW": ("Baseline weighting", "#6B6B6B", "--", "s"), "ipw": ("Path IPW", "#8C6D31", "-.", "^"),
      "gcomp": ("g-computation", "#D55E00", (0, (5, 1.5)), "D"), "dr": ("Doubly robust, truncated (ours)", "#0072B2", "-", "o")}
fig, ax = plt.subplots(1, 3, figsize=(4.57, 2.75), sharey=True)
def ln(a, x, y, k):
    lab, c, ls, mk = ST[k]; o = k == "gcomp"
    a.plot(x, y, ls=ls, color=c, marker=mk, ms=4.6 if o else 3.6, lw=1.6 if k in ("dr", "gcomp") else 1.0, label=lab, mfc="white" if o else c, zorder=5 if k == "dr" else 4 if o else 2)
for k, m in (("naive", "naive"), ("baseW", "baseW"), ("ipw", "ipw"), ("gcomp", "gcomp_hist"), ("dr", "dr_hist_trunc")):
    ln(ax[0], Ks, [g(1, K, m, 2702) for K in Ks], k)
    if k != "naive": ln(ax[1], kx, [g(1, 5, m, s) for _, s in kap], k)
for k, m in (("gcomp", "gcomp_sim"), ("dr", "dr_sim_trunc")):
    ln(ax[2], Ks, [g(0, K, m, 2701) for K in Ks], k)
ax[1].set_xscale("log", base=2); ax[1].set_xticks(kx); ax[1].set_xticklabels(map(str, kx)); ax[1].minorticks_off()
for a, t, xl in zip(ax, ("(a) Policy B, $\\kappa=20$", "(b) Policy B, $K=5$", "(c) Policy A, wrong\noutcome model"), ("Horizon $K$ (days)", "Confounding $\\kappa$", "Horizon $K$ (days)")):
    a.axhline(.9, color="k", lw=.6, ls=(0, (4, 3)), zorder=1); a.set_title(t); a.set_xlabel(xl); a.set_ylim(.4, .96); a.set_yticks([.4, .5, .6, .7, .8, .9])
ax[0].set_xticks(Ks); ax[2].set_xticks(Ks); ax[0].set_ylabel("Coverage")
h, l = ax[0].get_legend_handles_labels()
fig.subplots_adjust(left=.105, right=.995, top=.87, bottom=.375, wspace=.1)
fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(.53, -.015), columnspacing=1.6, handlelength=2.8)
fig.savefig(sys.argv[2], bbox_inches="tight", pad_inches=0.02)
