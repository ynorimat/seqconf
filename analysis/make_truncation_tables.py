"""make_truncation_tables.py RESULTS_DIR OUT -- what the truncation changes, and Algorithm 1 exactly as stated.
Writes OUT/tab_truncation.tex, OUT/tab_alg1.tex and OUT/truncation_facts.tex from results/icu/confirm, results/tumour/raw and results/algorithm1/summary_alg1.csv."""
import math, sys
import numpy as np, pandas as pd
RES, OUT = sys.argv[1:3]
f3 = lambda v: f"{v:.3f}"
up = lambda v: f"{math.ceil(v * 1000 - 1e-9) / 1000:.3f}"
F = {}
ROWS = [("Tumour, A, none", "tumour/raw/E1_A_none", 5, "dr_hist"), ("Tumour, A, radio first", "tumour/raw/E1_A_radio1", 5, "dr_hist"),
        ("Tumour, B, none", "tumour/raw/E1_B_none", 5, "dr_hist"), ("Tumour, B, radio first", "tumour/raw/E1_B_radio1", 4, "dr_hist"),
        ("Intensive care, none, $\\gamma=1$", "icu/confirm/CF_none_g1", 6, "dr_sel"), ("Intensive care, none, $\\gamma=2$", "icu/confirm/CF_none_g2", 6, "dr_sel"),
        ("Intensive care, treatment 1 first, $\\gamma=1$", "icu/confirm/CF_t1first_g1", 6, "dr_sel"), ("Intensive care, treatment 1 first, $\\gamma=2$", "icu/confirm/CF_t1first_g2", 6, "dr_sel")]
L, X = [], {}
for lab, f, K, m in ROWS:
    d = pd.read_csv(f"{RES}/{f}.csv"); d = d[(d.K == K)].pivot(index="rep", columns="method", values="coverage")
    u, t = d[m], d[m + "_trunc"]; ok = u.notna() & t.notna(); u, t = u[ok], t[ok]; e = t - u
    X[f.split("/")[-1]] = dict(u=u, t=t, e=e, base=d.baseW[ok])
    L.append(f"{lab} & {K} & {len(u)} & {f3(u.mean())} & {f3(t.mean())} & {e.mean():+.3f} ({up(e.sem())}) & {f3(u.std())} & {f3(t.std())} & {f3(u.min())} & {f3(t.min())}\\\\".replace("-0.", "$-$0.").replace("+0.", "$+$0."))
open(f"{OUT}/tab_truncation.tex", "w").write("\n".join(L[:4]) + "\n\\midrule\n" + "\n".join(L[4:]) + "\n")
ic = [X[k] for k in ("CF_none_g1", "CF_none_g2", "CF_t1first_g1", "CF_t1first_g2")]
no = ic[:2]
F["trNoGainMin"] = f3(min(x["e"].mean() for x in no)); F["trNoGainMax"] = f3(max(x["e"].mean() for x in no))
F["trNoLowU"] = f3(min(x["u"].min() for x in no)); F["trNoLowT"] = f3(min(x["t"].min() for x in no))
h = X["CF_t1first_g2"]
F["trHardU"], F["trHardT"] = f3(h["u"].mean()), f3(h["t"].mean()); F["trHardGain"] = f3(h["e"].mean()); F["trHardGainSE"] = up(h["e"].sem())
F["trHardLowU"], F["trHardLowT"] = f3(h["u"].min()), f3(h["t"].min())
b = h["t"] - h["base"]; F["trHardVsBase"] = f"{b.mean():+.3f}".replace("-", "$-$"); F["trHardVsBaseSE"] = up(b.sem())
x = X["E1_B_none"]; F["trBnSdU"], F["trBnSdT"] = f3(x["u"].std()), f3(x["t"].std())
F["trIcSdUMin"], F["trIcSdUMax"] = f3(min(q["u"].std() for q in ic)), f3(max(q["u"].std() for q in ic))
F["trIcSdTMin"], F["trIcSdTMax"] = f3(min(q["t"].std() for q in ic)), f3(max(q["t"].std() for q in ic))
z3 = pd.read_csv(f"{RES}/icu/explore/PN_none_g3.csv"); z3 = z3[z3.K == 6].pivot(index="rep", columns="method", values="coverage")
F["trExpU"], F["trExpT"], F["trExpLowU"], F["trExpLowT"] = f3(z3.dr_tr2.mean()), f3(z3.dr_tr2_trunc.mean()), f3(z3.dr_tr2.min()), f3(z3.dr_tr2_trunc.min())
F["trIcUMin"], F["trIcUMax"] = f3(min(q["u"].mean() for q in ic)), f3(max(q["u"].mean() for q in ic))
F["trBnU"], F["trBnT"] = f3(X["E1_B_none"]["u"].mean()), f3(X["E1_B_none"]["t"].mean())
F["trUMaxSE"] = up(max([q["u"].sem() for q in ic] + [pd.read_csv(f"{RES}/icu/explore/{c}.csv").query("K == 6 and method == 'dr_tr2'").coverage.sem() for c in ("PN_none_g05", "PN_none_g1", "PN_none_g2", "PN_none_g3")]))
F["trAllSdRed"] = str(sum(q["t"].std() < q["u"].std() for q in X.values())) + " of " + str(len(X))
# ---- Algorithm 1 as stated
T = pd.read_csv(f"{RES}/algorithm1/summary_alg1.csv").set_index(["setting", "model", "version", "K"])
L = []
for s, lab in (("E1_A_none", "A, none"), ("E1_A_radio1", "A, radio first"), ("E1_B_none", "B, none"), ("E1_B_radio1", "B, radio first")):
    for mod, ml in (("hist", "ten days"), ("sim", "one day")):
        KM = 4 if s == "E1_B_radio1" else 5
        for v, vl in (("default", "default"), ("stated", "as stated")):
            r = [T.loc[(s, mod, v, K)] for K in range(1, KM + 1)]
            L.append(f"{lab if v == 'default' else ''} & {ml if v == 'default' else ''} & {vl} & " + " & ".join([f3(q.coverage) for q in r] + ["--"] * (5 - KM))
                     + f" & {100 * r[-1].whole:.0f} & {r[-1].ratio:.2f}\\\\")
    L.append("\\addlinespace[2pt]")
open(f"{OUT}/tab_alg1.tex", "w").write("\n".join(L[:-1]) + "\n")
q = T.xs("stated", level="version").reset_index(); q = q[~((q.setting == "E1_B_radio1") & (q.K == 5))]
F["alDiffMin"] = f"{q['diff'].min():.3f}"; F["alDiffMax"] = f"{q['diff'].max():.3f}"
z = T.xs("stated", level="version"); zd = T.xs("default", level="version")
dw = (z.ratio / zd.ratio - 1).drop(("E1_B_radio1", "hist", 5), errors="ignore").drop(("E1_B_radio1", "sim", 5), errors="ignore")
F["alWidthMax"] = f"{100 * dw.max():.0f}"; F["alWholeMax"] = f"{100 * (z.whole - zd.whole).max():.0f}"; F["alMaxSE"] = up(q.se.max())
c = q[q.model == "hist"]; F["alHistMin"], F["alHistMax"] = f3(c.coverage.min()), f3(c.coverage.max())
open(f"{OUT}/truncation_facts.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in F.items()))
