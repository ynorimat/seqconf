"""make_neural_table.py OUT OVERLAP.csv RAW.csv [RAW2.csv ...] -- tables and numbers of the comparison with the intervals of neural models
(results/neural/*.csv; pre-specification: neural/prespec_neural_20261224.md). Writes OUT/tab_neural.tex, tab_app_neural.tex, tab_app_bncde.tex, neural_facts.tex."""
import os, sys
import pandas as pd
out = sys.argv[1]
d = pd.concat([pd.read_csv(f) for f in sys.argv[3:]])
c = d.groupby(["variant", "policy", "target", "K", "method"]).agg(cov=("coverage", "mean"), se=("coverage", "sem"), s=("score", "mean"), w=("width", "mean"), n=("rep", "nunique"))
ess = d[(d.method == "dr_trunc") & (d.variant == "G2")].groupby(["policy", "target", "K"]).ess.mean()
SET = [("A", "none", "Policy A, no treatment"), ("A", "radio1", "Policy A, radiotherapy first"), ("B", "none", "Policy B, no treatment"), ("B", "radio1", "Policy B, radiotherapy first")]
NAME = {"G1": "G-Net, pooled", "G2": "G-Net, by treatment", "G3": "\\quad ensemble", "BNCDE": "BNCDE"}
V = [v for v in ("G1", "G2", "G3", "BNCDE") if v in d.variant.unique()]
f3 = lambda x: f"{x:.3f}"[1:] if x < 1 else "1.00"
def cell(v, p, t, K, m, col="cov"):
    return c.loc[(v, p, t, K, m), col] if (v, p, t, K, m) in c.index else None
L = []                                               # main table: coverage at K = 1 and at the longest horizon that every model has
for v in V:
    for m, lab in (("own", "own"), ("dr_trunc", "calibrated")):
        if v == "G3" and m != "own":
            continue
        x = []
        for p, t, _ in SET:
            for K in (1, 3 if (p, t) == ("B", "radio1") else 5):
                q = cell(v, p, t, K, m); x.append(f3(q) if q is not None else "--")
        L.append(f"{NAME[v] if m == 'own' else ''} & {lab} & " + " & ".join(x) + "\\\\")
open(f"{out}/tab_neural.tex", "w").write("\n".join(L) + "\n")
L = []                                               # appendix table: every cell, with the interval score
for p, t, lab in SET:
    L.append(f"\\multicolumn{{12}}{{l}}{{\\emph{{{lab}}}}}\\\\")
    for K in range(1, 6):
        if (p, t, K) not in ess.index:
            continue
        r = [f"{K}", f"{ess[(p, t, K)]:.0f}"]
        for v in ("G1", "G2"):
            r += [f3(cell(v, p, t, K, m)) for m in ("own", "gcomp", "dr_trunc")]
        r += [f3(cell("G2", p, t, K, "ipw"))] + [f"{cell('G2', p, t, K, m, 's'):.3f}" for m in ("own", "dr_trunc")] + [f3(cell("G3", p, t, K, "own"))]
        L.append(" & ".join(r) + "\\\\")
open(f"{out}/tab_app_neural.tex", "w").write("\n".join(L) + "\n")
b = "BNCDE" in V
if b:                                                # appendix table of the BNCDE
    eb = d[(d.method == "dr_trunc") & (d.variant == "BNCDE")].groupby(["policy", "target", "K"]).ess.mean(); L = []
    for p, t, lab in SET:
        L.append(f"\\multicolumn{{10}}{{l}}{{\\emph{{{lab}}}}}\\\\")
        for K in (1, 3, 5):
            if (p, t, K) in eb.index:
                x = lambda m, col="cov": cell("BNCDE", p, t, K, m, col)
                L.append(" & ".join([f"{K}", f"{eb[(p, t, K)]:.0f}"] + [f3(x(m)) for m in ("own", "ipw", "gcomp", "dr_trunc")] + [f"{x(m, q):.3f}" for q in ("w", "s") for m in ("own", "dr_trunc")]) + "\\\\")
    open(f"{out}/tab_app_bncde.tex", "w").write("\n".join(L) + "\n")
F = {}                                               # numbers for the text
def rng(name, v, m, p, t=("none", "radio1"), Ks=range(1, 6)):
    x = [cell(q, p, s, K, m) for q in v for s in t for K in Ks if cell(q, p, s, K, m) is not None and (p, s, K) in ess.index]
    F[name + "Min"], F[name + "Max"] = f"{min(x):.3f}", f"{max(x):.3f}"
rng("nnAownPooled", ["G1"], "own", "A"); rng("nnAownStrat", ["G2"], "own", "A"); rng("nnAcal", ["G1", "G2"], "dr_trunc", "A")
rng("nnArOwnPooled", ["G1"], "own", "A", ["radio1"]); rng("nnAnOwnPooled", ["G1"], "own", "A", ["none"])
rng("nnArOwnStrat", ["G2"], "own", "A", ["radio1"]); rng("nnAens", ["G3"], "own", "A")
rng("nnBnCalPooled", ["G1"], "dr_trunc", "B", ["none"]); rng("nnBnCalStrat", ["G2"], "dr_trunc", "B", ["none"]); rng("nnBnOwnPooled", ["G1"], "own", "B", ["none"])
rng("nnBrCal", ["G1", "G2"], "dr_trunc", "B", ["radio1"]); rng("nnBrOwnStrat", ["G2"], "own", "B", ["radio1"]); rng("nnBrOwnPooled", ["G1"], "own", "B", ["radio1"])
if b:
    N2 = ("none", "radio1")
    for name, m, p, t in (("Aown", "own", "A", N2), ("Acal", "dr_trunc", "A", N2), ("Bown", "own", "B", N2), ("Bcal", "dr_trunc", "B", N2), ("BnOwn", "own", "B", N2[:1]), ("BnCal", "dr_trunc", "B", N2[:1]),
                          ("BrOwn", "own", "B", N2[1:]), ("BrCal", "dr_trunc", "B", N2[1:])):
        rng("nb" + name, ["BNCDE"], m, p, t)
    for name, m in (("Cal", "dr_trunc"), ("G", "gcomp"), ("Ipw", "ipw")):
        x = c.loc["BNCDE"]["cov"].unstack("method")[m]; F[f"nb{name}Min"], F[f"nb{name}Max"] = f"{x.min():.3f}", f"{x.max():.3f}"
    y = c.loc["BNCDE"]["se"].unstack("method"); F["nbMaxSE"] = f"{y[['own', 'dr_trunc']].max().max():.3f}"; F["nbMaxSEall"] = f"{y.max().max():.3f}"; F["nbReps"] = int(c.loc["BNCDE"]["n"].max())
for v, w in (("G1", "Pooled"), ("G2", "Strat"), ("BNCDE", "Bncde"))[:3 if b else 2]:
    a = c.loc[v]["cov"].unstack("method"); a = a[a.dr_trunc.notna()]; e = ess.loc[a.index] >= 50; ok = ((a.dr_trunc - .9).abs() <= .02) & e
    F[f"nnCells{w}"], F[f"nnGood{w}"], F[f"nnWithin{w}"] = len(a), int(e.sum()), int(ok.sum())
    F[f"nnMeanOwn{w}"], F[f"nnMeanCal{w}"] = f"{(a.own - .9).abs().mean():.3f}", f"{(a.dr_trunc - .9).abs().mean():.3f}"
s = d[(d.variant == "G2") & (d.policy == "A") & (d.target == "none") & (d.K == 5)]; s = s.assign(seed=s.rep % 5).groupby(["method", "seed"]).coverage.mean()
for m, w in (("own", "Own"), ("dr_trunc", "Cal")):
    F[f"nnSeed{w}Min"], F[f"nnSeed{w}Max"] = f"{s[m].min():.3f}", f"{s[m].max():.3f}"
o = pd.read_csv(sys.argv[2]).groupby(["policy", "target"])[["below_1pct", "below_01pct"]].mean() * 100
F["nnRareB"], F["nnVeryRareB"], F["nnRareA"], F["nnVeryRareA"] = (f"{o.loc[k, q]:.0f}" for k, q in ((("B", "radio1"), "below_1pct"), (("B", "radio1"), "below_01pct"), (("A", "radio1"), "below_1pct"), (("A", "radio1"), "below_01pct")))
g = pd.read_csv(os.path.join(os.path.dirname(sys.argv[2]), "rare_check.csv")).groupby(["policy", "variant", "method"])[["cov_rare", "cov_rest"]].mean()
for m, w in (("own", "Own"), ("dr_trunc", "Cal")):
    F[f"nnRc{w}Rare"], F[f"nnRc{w}Rest"] = (f"{x:.3f}" for x in g.loc[("B", "G2", m)])
F["nnMaxSE"] = f"{c[c.index.get_level_values('method').isin(['own', 'dr_trunc']) & (c.index.get_level_values('variant') != 'BNCDE')]['se'].max():.3f}"; F["nnReps"] = int(c.loc["G1"]["n"].max())
open(f"{out}/neural_facts.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in F.items()))
