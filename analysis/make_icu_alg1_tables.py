"""make_icu_alg1_tables.py RESULTS_DIR OUT -- intensive-care benchmark: Algorithm 1 exactly as stated, the procedures RSP and RSCP, and
coverage among the patients least likely to follow the sequence (icu/alg1/prespec_icu_alg1_20261228.md).
Writes OUT/tab_app_rscp_ic.tex, OUT/tab_alg1_ic.tex, OUT/tab_low.tex and OUT/icalg_facts.tex from results/icu/alg1, after the checks
fixed in the design: every row of the published confirmation run (repetitions 0-49) is reproduced; RSCP with the true weights."""
import math, sys
import numpy as np, pandas as pd
RES, OUT = sys.argv[1:3]
SET = [("CF_none_g1", "No treatment, $\\gamma=1$"), ("CF_none_g2", "No treatment, $\\gamma=2$"),
       ("CF_t1first_g1", "Treatment 1 first, $\\gamma=1$"), ("CF_t1first_g2", "Treatment 1 first, $\\gamma=2$")]
HARD = "CF_t1first_g2"; KS = range(1, 7); key = ["rep", "K", "method"]
R = []
for s, _ in SET:
    a = pd.read_csv(f"{RES}/icu/alg1/{s}.csv.gz"); p = pd.read_csv(f"{RES}/icu/confirm/{s}.csv").set_index(key)
    assert not a.duplicated(key).any() and (a.groupby(["K", "method"]).rep.nunique() == 100).all(), s
    q = a.set_index(key).loc[p.index]
    for c in ("coverage", "width_cm", "frac_inf"): assert np.array_equal(p[c], q[c], equal_nan=True), (s, c)
    o = a[a.method == "oracle"].set_index(["rep", "K"]).width_cm
    a["ratio"] = a.width_cm.to_numpy() / o.loc[pd.MultiIndex.from_frame(a[["rep", "K"]])].to_numpy(); a["setting"] = s; R.append(a)
R = pd.concat(R, ignore_index=True)
idx = ["setting", "K", "rep"]
piv = lambda d, c: d.pivot(index=idx, columns="method", values=c)
A = {"50": R[R.rep < 50], "100": R}                       # repetitions of the confirmation run (primary) and all repetitions
C = {k: piv(v, "coverage") for k, v in A.items()}
M = {k: v.groupby(level=[0, 1]).mean() for k, v in C.items()}
W = {k: piv(v, "frac_inf").groupby(level=[0, 1]).mean() for k, v in A.items()}
RT = {k: piv(v, "ratio").groupby(level=[0, 1]).mean() for k, v in A.items()}   # over the repetitions with a finite threshold
f3 = lambda v: f"{v:.3f}"
s3 = lambda v: f"{v:.3f}"[1:] if round(v, 3) < 1 else "1.00"
up = lambda v: f"{math.ceil(v * 1000 - 1e-9) / 1000:.3f}"
F = {}
# ---- RSP and RSCP
P = ["dr_sel_trunc", "rsp_sel", "rscp_sel", "rscp_sel_trunc"]; L = []
assert max(W[k][m].max() for k in W for m in P[:2]) == 0  # as the caption says: ours and RSP never returned the whole line
for s, lab in SET:
    L.append(f"\\multicolumn{{15}}{{l}}{{\\emph{{{lab}}}}}\\\\")
    for K in KS:
        i = (s, K); r = [str(K)] + [s3(M["50"].loc[i, m]) for m in P] + [f"{100 * W['50'].loc[i, m]:.0f}" for m in P[2:]]
        r += [f"{RT['50'].loc[i, m]:.2f}" if W["50"].loc[i, m] <= .5 else "--" for m in P] + [s3(M["100"].loc[i, m]) for m in P]
        L.append(" & ".join(r) + "\\\\")
open(f"{OUT}/tab_app_rscp_ic.tex", "w").write("\n".join(L) + "\n")
good = lambda k, m: int((((M[k][m] - .9).abs() <= .02) & (W[k][m] <= .05)).sum())      # reporting rule of the tumour comparison
F["iaCells"] = len(M["50"])
for n, m in zip(("Ours", "Rsp", "Rscp", "Trunc"), P): F[f"iaGood{n}"], F[f"iaGoodAll{n}"] = good("50", m), good("100", m)
F["iaRspOurs"] = f3((M["50"].dr_sel_trunc - M["50"].rsp_sel).max()); F["iaRspOursAll"] = f3((M["100"].dr_sel_trunc - M["100"].rsp_sel).max())
F["iaRspMin"] = f3(M["50"].rsp_sel.min()); F["iaRscpMin"] = f3(M["50"].rscp_sel.min()); F["iaTruncMin"] = f3(M["50"].rscp_sel_trunc.min())
F["iaTrueMin"] = f3(min(M[k].rscp_sel_true.min() for k in M))
w = 100 * W["50"].rscp_sel; e = w.drop(HARD, level=0)
F["iaRscpWholeHardMin"], F["iaRscpWholeHardMax"] = f"{w[HARD].min():.0f}", f"{w[HARD].max():.0f}"
F["iaRscpWholeThree"] = f"{e[e.index.get_level_values('K') <= 3].max():.0f}"
x = e.xs(6, level="K"); F["iaRscpWholeSixMin"], F["iaRscpWholeSixMax"] = f"{x.min():.0f}", f"{x.max():.0f}"
t = 100 * W["50"].rscp_sel_trunc; F["iaTruncWholeHard"] = f"{t[(HARD, 6)]:.0f}"; F["iaTruncWholeOther"] = f"{t.drop(HARD, level=0).max():.0f}"
B = C["50"].B_rscp_sel.groupby(level=[0, 1]).median()
F["iaBnoneOne"], F["iaBnoneSix"] = f"{B[('CF_none_g1', 1)]:.0f}", f"{B[('CF_none_g1', 6)]:.0f}"; F["iaBhardOne"], F["iaBhardSix"] = f"{B[(HARD, 1)]:.0f}", f"{B[(HARD, 6)]:,.0f}".replace(",", "{,}")
F["iaMaxSE"] = up(C["50"][P].groupby(level=[0, 1]).sem().max().max())
# ---- Algorithm 1 as stated
V = [("dr_sel_trunc", "default"), ("dr_sel_alg1", "as stated")]; L = []
for s, lab in SET:
    for m, vl in V:
        L.append(f"{lab if vl == 'default' else ''} & {vl} & " + " & ".join(s3(M["50"].loc[(s, K), m]) for K in KS) + f" & {RT['50'].loc[(s, 6), m]:.2f} & "
                 + " & ".join(s3(M["100"].loc[(s, K), m]) for K in KS) + "\\\\")
    L.append("\\addlinespace[2pt]")
open(f"{OUT}/tab_alg1_ic.tex", "w").write("\n".join(L[:-1]) + "\n")
for k, n in (("50", ""), ("100", "All")):
    d = C[k].dr_sel_alg1 - C[k].dr_sel_trunc; g = d.groupby(level=[0, 1])
    F[f"iaDiffMin{n}"], F[f"iaDiffMax{n}"], F[f"iaDiffSE{n}"] = f3(g.mean().min()), f3(g.mean().max()), up(g.sem().max())
    F[f"iaStatedMin{n}"], F[f"iaStatedMax{n}"] = f3(M[k].dr_sel_alg1.min()), f3(M[k].dr_sel_alg1.max())
    F[f"iaWhole{n}"] = f"{100 * W[k][['dr_sel_trunc', 'dr_sel_alg1']].max().max():.0f}"
    F[f"iaWidthMax{n}"] = f"{100 * (RT[k].dr_sel_alg1 / RT[k].dr_sel_trunc - 1).max():.0f}"
F["iaAlgMaxSE"] = up(C["50"][[m for m, _ in V]].groupby(level=[0, 1]).sem().max().max())
dev = lambda k, m: ((C[k][m] - .9) ** 2).groupby(level=[0, 1]).mean() ** .5
F["iaDevDefault"], F["iaDevStated"] = f3(dev("50", "dr_sel_trunc").mean()), f3(dev("50", "dr_sel_alg1").mean())
b6 = 100 * (C["50"].dr_sel_alg1.xs(6, level="K") < .88).groupby(level=0).mean(); F["iaLowSixMin"], F["iaLowSixMax"] = f"{b6.min():.0f}", f"{b6.max():.0f}"
F["iaStatedWorst"] = f3(C["50"].dr_sel_alg1.min())
g = lambda x: x.groupby(level=[0, 1]).mean()                 # the difference in two parts: rounding of the level, step to the next grid point
F["iaLevelMax"] = f3(g(C["50"].dr_sel_trunc_g - C["50"].dr_sel_trunc).abs().max())
z = (M["50"].xs(6, level="K") - .9).abs()                 # closer to nominal at K = 6 than both baselines (S2)?
F["iaCloserSix"] = int(((z.dr_sel_alg1 < z.baseW) & (z.dr_sel_alg1 < z.ipw)).sum())
# ---- patients least likely to follow the sequence
Q = [("baseW", "Baseline weighting"), ("ipw", "Path IPW"), ("gcomp_sel", "g-computation"), ("dr_sel_trunc", "DR, default"), ("dr_sel_alg1", "DR, as stated"),
     ("rscp_sel_trunc", "RSCP$_L$"), ("wcp_oracle", "True weights$^\\dagger$"), ("oracle", "Oracle interval$^\\dagger$")]; L = []
for j, (s, lab) in enumerate(SET):
    L.append(f"\\multicolumn{{13}}{{l}}{{\\emph{{{lab}}}}}\\\\")
    for m, ml in Q: L.append(f"{ml} & " + " & ".join(s3(M["50"].loc[(s, K), f"{m}@{g}"]) for g in ("low", "high") for K in KS) + "\\\\")
    if j < 3: L.append("\\addlinespace[2pt]")
open(f"{OUT}/tab_low.tex", "w").write("\n".join(L) + "\n")
m5, mA = M["50"], M["100"]
for m, n in (("dr_sel_trunc", "D"), ("dr_sel_alg1", "S"), ("oracle", "O"), ("baseW", "B")):
    for q, h in (("Low", "low"), ("High", "high")): v = m5[f"{m}@{h}"]; F[f"ia{q}{n}Min"], F[f"ia{q}{n}Max"] = f3(v.min()), f3(v.max())
F["iaHighDbelow"] = f3((m5["oracle@high"] - m5["dr_sel_trunc@high"]).max()); F["iaLowIbelow"] = f3((m5["oracle@low"] - m5["ipw@low"]).max())
F["iaLowDbelow"] = f3((m5["oracle@low"] - m5["dr_sel_trunc@low"]).max()); F["iaLowDbelowAll"] = f3((mA["oracle@low"] - mA["dr_sel_trunc@low"]).max())
F["iaLowSbelow"] = f3((m5["oracle@low"] - m5["dr_sel_alg1@low"]).max()); F["iaLowGbelow"] = f3((m5["oracle@low"] - m5["gcomp_sel@low"]).max())
cols = [f"{m}@{g}" for m, _ in Q for g in ("low", "high")]
F["iaLowMaxSE"] = up(C["50"][[c for c in cols if not c.startswith(("ipw", "rscp"))]].groupby(level=[0, 1]).sem().max().max())
F["iaLowMaxSEall"] = up(C["50"][cols].groupby(level=[0, 1]).sem().max().max())
F["iaLowChange"] = f3((mA[cols] - m5[cols]).abs().max().max()); F["iaLowChangeD"] = f3((mA[[c for c in cols if c.startswith("dr_")]] - m5[[c for c in cols if c.startswith("dr_")]]).abs().max().max())
KEEP = """iaCells iaGoodOurs iaGoodRsp iaGoodRscp iaGoodTrunc iaGoodAllOurs iaGoodAllRsp iaGoodAllRscp iaGoodAllTrunc iaRspOurs iaRscpMin iaTruncMin iaTrueMin
 iaRscpWholeHardMin iaRscpWholeHardMax iaRscpWholeThree iaRscpWholeSixMin iaRscpWholeSixMax iaTruncWholeHard iaTruncWholeOther iaBnoneOne iaBnoneSix iaBhardOne iaMaxSE
 iaDiffMin iaDiffMax iaDiffSE iaDiffMinAll iaDiffMaxAll iaLevelMax iaStatedMin iaStatedMax iaWidthMax iaAlgMaxSE iaDevDefault iaDevStated iaStatedWorst iaCloserSix
 iaLowDMin iaLowDMax iaHighDMin iaHighDMax iaLowOMin iaLowOMax iaHighOMin iaHighOMax iaLowBMin iaLowBMax iaLowDbelow iaHighDbelow iaLowDbelowAll iaLowSbelow iaLowGbelow
 iaLowIbelow iaLowMaxSE iaLowMaxSEall iaLowChangeD""".split()
open(f"{OUT}/icalg_facts.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{F[k]}}}\n" for k in KEEP))
