"""make_spread_tables.py RESULTS_DIR OUT -- how far the coverage of a single calibration is from the nominal level, for
g-computation and for the doubly robust calibration at its two truncation levels (Appendix C.12; post hoc analysis).
Writes OUT/tab_spread.tex, OUT/tab_spread_detail.tex and OUT/spread_facts.tex from the per-repetition results in
results/icu/confirm, results/extra/x1 and results/extra/x2 (repetitions of the main runs)."""
import sys
import numpy as np, pandas as pd
RES, OUT = sys.argv[1:3]
dev = lambda c: float(np.sqrt(((c - 0.9) ** 2).mean()))     # typical deviation: root mean square of coverage - 0.90
low = lambda c: float(100 * (c < 0.88).mean())              # share of repetitions below 0.88, per cent
f3 = lambda v: f"{v:.3f}"
x1 = pd.read_csv(f"{RES}/extra/x1/x1_raw.csv.gz"); x1 = x1[x1.t0 == 18]
x2 = pd.read_csv(f"{RES}/extra/x2/x2_raw.csv.gz")
x2 = x2[((x2.policy == 0) & (x2.n == 5000)) | ((x2.policy == 1) & (x2.n == 10000))].assign(gamma=lambda d: d.policy)
# the runs with both levels repeat the published ones: check this for the confirmation run and the tumour runs
for f, d, t, g in [("icu/confirm/CF_none_g1", x1, "none", 1), ("icu/confirm/CF_none_g2", x1, "none", 2), ("icu/confirm/CF_t1first_g1", x1, "t1first", 1),
                   ("icu/confirm/CF_t1first_g2", x1, "t1first", 2), ("tumour/raw/E1_A_none", x2, "none", 0), ("tumour/raw/E1_A_radio1", x2, "radio1", 0),
                   ("tumour/raw/E1_B_none", x2, "none", 1), ("tumour/raw/E1_B_radio1", x2, "radio1", 1)]:
    m = ["gcomp_sel", "dr_sel_trunc"] if d is x1 else ["gcomp_hist", "dr_hist_trunc", "gcomp_sim", "dr_sim_trunc"]
    a = pd.read_csv(f"{RES}/{f}.csv"); a = a[a.method.isin(m)].set_index(["rep", "K", "method"]).coverage
    b = d[(d.target == t) & (d.gamma == g) & d.method.isin(m)].set_index(["rep", "K", "method"]).coverage
    assert len(a) and np.allclose(a, b.loc[a.index], atol=1e-9, equal_nan=True), f


def cells(d, model):
    """typical deviation and share below 0.88 of the three methods in every setting and horizon"""
    names = {"g": f"gcomp_{model}", "d": f"dr_{model}_trunc", "b": f"dr_{model}_trunc_b"}
    c = d[d.method.isin(names.values())].groupby(["target", "gamma", "K", "method"]).coverage
    s, l, mn = c.apply(dev).unstack(), c.apply(low).unstack(), c.mean().unstack()
    return {k: pd.DataFrame({"s": s[v], "l": l[v], "m": mn[v]}) for k, v in names.items()}


F, L = {}, []
GROUPS = [("Tumour, ten-day model", x2, "hist", "TH"), ("Tumour, one-day model", x2, "sim", "TS"),
          ("Intensive care, chosen by the rule", x1[x1.rep < 50], "sel", "IR"), ("Intensive care, linear, 1 h", x1, "h1", "IA"),
          ("Intensive care, linear, 3 h", x1, "tr", "IB"), ("Intensive care, linear, 12 h", x1, "tr2", "IC"),
          ("Intensive care, linear, 12 h, no $X$", x1, "r12nx", "ID"), ("Intensive care, boosted trees", x1, "gbm", "IE")]
CELL = {}
for lab, d, m, k in GROUPS:
    c = CELL[k] = cells(d, m); n = len(c["g"])
    L.append(f"{lab} & {n} & " + " & ".join(f3(c[a].s.mean()) for a in "gdb") + f" & {(c['d'].s < c['g'].s).sum()} & {(c['b'].s < c['g'].s).sum()} & "
             + f"{(c['b'].s < c['d'].s).sum()} & " + " & ".join(f"{c[a].l.mean():.0f}" for a in "gdb") + "\\\\")
open(f"{OUT}/tab_spread.tex", "w").write("\n".join(L[:2]) + "\n\\midrule\n" + "\n".join(L[2:]) + "\n")
# every setting and horizon: ten-day model (tumour), model chosen by the rule (intensive care)
D = []
SET = [("TH", "none", 0, "Tumour, A, none"), ("TH", "radio1", 0, "Tumour, A, radio first"), ("TH", "none", 1, "Tumour, B, none"), ("TH", "radio1", 1, "Tumour, B, radio first"),
       ("IR", "none", 1, "Intensive care, none, $\\gamma=1$"), ("IR", "none", 2, "Intensive care, none, $\\gamma=2$"),
       ("IR", "t1first", 1, "Intensive care, treatment 1 first, $\\gamma=1$"), ("IR", "t1first", 2, "Intensive care, treatment 1 first, $\\gamma=2$")]
for i, (k, t, g, lab) in enumerate(SET):
    for a, al in zip("gdb", ("g", "DR", "DR$_b$")):
        c = CELL[k][a].loc[(t, g)]
        D.append((lab if a == "g" else "") + f" & {al} & " + " & ".join(f3(c.s[K]) if K in c.index else "--" for K in range(1, 7)) + " & "
                 + " & ".join(f"{c.l[K]:.0f}" if K in c.index else "--" for K in range(1, 7)) + "\\\\")
    if i < 7: D.append("\\addlinespace")
open(f"{OUT}/tab_spread_detail.tex", "w").write("\n".join(D) + "\n")
# numbers for the text
rng = lambda v: (f"{v.min():.0f}", f"{v.max():.0f}")
c = CELL["IR"]; at6 = lambda a: c[a].l.xs(6, level="K")
F["spIcG"], F["spIcD"], F["spIcB"] = (f3(c[a].s.mean()) for a in "gdb")
F["spIcCells"] = len(c["g"]); F["spIcDwins"] = (c["d"].s < c["g"].s).sum(); F["spIcBoverD"] = (c["b"].s < c["d"].s).sum()
F["spIcMeanGap"] = f3((c["g"].m - c["d"].m).abs().max())
F["spIcGlowMin"], F["spIcGlowMax"] = rng(at6("g")); F["spIcDlowMin"], F["spIcDlowMax"] = rng(at6("d")); F["spIcBlowMin"], F["spIcBlowMax"] = rng(at6("b"))
q = x1[x1.rep < 50]
F["spIcGworst"] = f3(q[q.method == "gcomp_sel"].coverage.min()); F["spIcDworst"] = f3(q[q.method == "dr_sel_trunc"].coverage.min()); F["spIcBworst"] = f3(q[q.method == "dr_sel_trunc_b"].coverage.min())
F["spIcBmin"], F["spIcBmax"] = f3(c["b"].m.min()), f3(c["b"].m.max())
F["spIcBhardMin"] = f3(c["b"].m.loc[("t1first", 2)].min())
five = {a: pd.concat([CELL[k][a] for k in ("IA", "IB", "IC", "ID", "IE")], keys=range(5)) for a in "gdb"}
F["spFvCells"] = len(five["g"]); F["spFvG"], F["spFvD"], F["spFvB"] = (f3(five[a].s.mean()) for a in "gdb")
F["spFvDwins"] = (five["d"].s < five["g"].s).sum(); F["spFvBwins"] = (five["b"].s < five["g"].s).sum(); F["spFvBoverD"] = (five["b"].s < five["d"].s).sum()
wm = {a: five[a].s.groupby(level=[1, 2, 3]).max() for a in "gdb"}
F["spFvWorstD"] = (wm["d"] < wm["g"]).sum(); F["spFvWorstB"] = (wm["b"] < wm["g"]).sum()
for k, p in (("TH", "spTh"), ("TS", "spTs")):
    c = CELL[k]; F[p + "G"], F[p + "D"], F[p + "B"] = (f3(c[a].s.mean()) for a in "gdb"); F[p + "Cells"] = len(c["g"]); F[p + "Dwins"] = (c["d"].s < c["g"].s).sum()
c = CELL["TH"]; a_ = lambda a: c[a].l.loc[("radio1", 0)]
F["spArGlowMin"], F["spArGlowMax"] = rng(a_("g")); F["spArDlowMin"], F["spArDlowMax"] = rng(a_("d"))
# how often the widths at the two levels differ by more than 10 per cent (log scale)
def differ(d, m):
    w = d.pivot_table(index=["target", "gamma", "K", "rep"], columns="method", values="width_cm")
    r = np.log(w[f"dr_{m}_trunc_b"] / w[f"dr_{m}_trunc"]).dropna()
    return (100 * (r.abs() > np.log(1.1))).groupby(level=[0, 1, 2]).mean()
h, s, r = differ(x2, "hist"), differ(x2, "sim"), differ(x1[x1.rep < 50], "sel")
F["spDiArMin"], F["spDiArMax"] = rng(h.loc[("radio1", 0)]); F["spDiBnMax"] = f"{h.loc[('none', 1)].max():.0f}"; F["spDiBrOne"] = f"{h.loc[('radio1', 1, 1)]:.0f}"
F["spDiBsMax"] = f"{s.loc[('none', 1)].max():.0f}"; F["spDiInMax"] = f"{r.loc['none'].max():.0f}"; F["spDiItMin"], F["spDiItMax"] = rng(r.loc["t1first"])
open(f"{OUT}/spread_facts.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in F.items()))
print(F)
