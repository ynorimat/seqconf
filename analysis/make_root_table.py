"""make_root_table.py RESULTS OUT_TABS -- the truncation level sqrt(n) (Appendix C.14, Tables 29 and 30): tab_root.tex, tab_root_icu.tex and root_facts.tex.
All methods use the first grid crossing of Algorithm 1 as stated. The rows of the rounded percentile level must equal those of results/algorithm1;
in the intensive-care benchmark every row shared with results/icu/alg1 must be equal."""
import sys
import numpy as np, pandas as pd
RES, OUT = sys.argv[1:3]
SET = [("E1_A_none", "A, none"), ("E1_A_radio1", "A, radioth. first"), ("E1_B_none", "B, none"), ("E1_B_radio1", "B, radioth. first")]
MOD = [("hist", "ten-day"), ("sim", "one-day")]; COL = [("g", "gcomp_{}_alg1"), ("q", "dr_{}_alg1"), ("r", "dr_{}_root"), ("i", "dr_{}_inf_alg1")]
td = lambda v: float(np.sqrt(np.mean((v - .9) ** 2))); T, tab, se = [], [], 0.0
for k, lab in SET:
    d = pd.read_csv(f"{RES}/root_level/raw/{k}.csv.gz", dtype=str, keep_default_na=False); o = pd.read_csv(f"{RES}/algorithm1/raw/{k}.csv", dtype=str, keep_default_na=False)
    m = d.merge(o[o.method.str.endswith("alg1")], on=["rep", "K", "method"], suffixes=("", "_o")); c = [x for x in o.columns if x not in ("rep", "K", "method")]
    bad = sum(int((m[x] != m[x + "_o"]).sum()) for x in c); print(k, "rows compared with results/algorithm1:", len(m), "differing cells:", bad); assert len(m) == o.method.str.endswith("alg1").sum() and bad == 0
    d["coverage"] = d.coverage.astype(float); d["K"] = d.K.astype(int); d["trunc"] = d.trunc.astype(float); n = float(d.n.iloc[0])
    for K, g in d.groupby("K"):
        w = g.pivot(index="rep", columns="method", values="coverage"); se = max(se, w.sem().max())
        for a, b in MOD: T.append(dict(set=k, lab=lab, K=K, model=b, level=g.trunc.median(), root=n ** .5, **{f"C{c}": w[t.format(a)].mean() for c, t in COL}, **{f"D{c}": td(w[t.format(a)]) for c, t in COL}))
T = pd.DataFrame(T); f = lambda x: f"{x:.3f}"[1:]
for k, lab in SET:
    t = T[T.set == k]; t = t[t.K == t.K.max()]
    for i, (_, r) in enumerate(t.iterrows()):
        tab.append(" & ".join([lab if i == 0 else "", str(r.K) if i == 0 else "", r.model, (f"{r.level:.0f} / {r.root:.0f}" if r.level >= 10 else f"{r.level:.1f} / {r.root:.0f}") if i == 0 else ""] + [x for c, _ in COL for x in (f(r["C" + c]), f(r["D" + c]))]) + r" \\")
open(f"{OUT}/tab_root.tex", "w").write("\n".join(tab) + "\n")
F = dict(rtDiffC=(T.Cq - T.Cr).abs().max(), rtDiffTD=(T.Dq - T.Dr).abs().max(), rtMaxSE=se)
r = T[(T.set == "E1_B_none") & (T.K == 5) & (T.model == "ten-day")].iloc[0]; F.update(rtBnQ=r.Dq, rtBnR=r.Dr, rtBnI=r.Di)
T.to_csv(f"{RES}/root_level/summary_root.csv", index=False, float_format="%.6f")

# intensive-care benchmark: four confirmation settings, K = 1..6; repetitions 0-49 (primary) and 0-99, three outcome models
ICU = [("CF_none_g1", "None, $\\gamma=1$"), ("CF_none_g2", "None, $\\gamma=2$"), ("CF_t1first_g1", "Treatment 1 first, $\\gamma=1$"), ("CF_t1first_g2", "Treatment 1 first, $\\gamma=2$")]; I, tab = [], []
for k, lab in ICU:
    d = pd.read_csv(f"{RES}/icu/root/{k}.csv.gz", dtype=str, keep_default_na=False); o = pd.read_csv(f"{RES}/icu/alg1/{k}.csv.gz", dtype=str, keep_default_na=False); o = o[o.method.isin(d.method)]
    m = d.merge(o, on=["rep", "K", "method"], suffixes=("", "_o")); c = [x for x in o.columns if x not in ("rep", "K", "method")]
    bad = sum(int((m[x] != m[x + "_o"]).sum()) for x in c); print(k, "rows compared with results/icu/alg1:", len(m), "differing cells:", bad); assert len(m) == len(o) and bad == 0
    for x in ("rep", "K", "coverage", "width_cm", "frac_inf"): d[x] = pd.to_numeric(d[x], errors="coerce")
    n = float(d.n.iloc[0])
    for reps, q in (("0-49", d[d.rep < 50]), ("0-99", d)):
        for K, g in q.groupby("K"):
            w, wd, fi = (g.pivot(index="rep", columns="method", values=v) for v in ("coverage", "width_cm", "frac_inf"))
            for a in ("sel", "tr", "tr2"):
                dd = (w[f"dr_{a}_alg1"] - .9).abs() - (w[f"dr_{a}_root"] - .9).abs()
                I.append(dict(repetitions=reps, set=k, lab=lab, K=K, model=a, level=w.trunc_level.median(), root=n ** .5, diff=dd.mean(), se_diff=dd.sem(), **{f"C{c}": w[t.format(a)].mean() for c, t in COL}, **{f"D{c}": td(w[t.format(a)]) for c, t in COL},
                              **{f"SE{c}": w[t.format(a)].sem() for c, t in COL}, **{f"W{c}": (wd[t.format(a)] / wd["oracle"]).mean() for c, t in COL}, **{f"whole{c}": fi[t.format(a)].mean() for c, t in COL}))
I = pd.DataFrame(I); P = I[(I.repetitions == "0-49") & (I.model == "sel")]; sg = lambda x: ("$-$" if round(x, 3) < 0 else "") + f"{abs(x):.3f}"[1:]
for k, lab in ICU:
    for i, (_, r) in enumerate(P[P.set == k].iterrows()):
        tab.append(" & ".join([lab if i == 0 else "", str(r.K), f"{r.level:.0f}" if r.level >= 10 else f"{r.level:.1f}"] + [x for c, _ in COL for x in (f(r["C" + c]), f(r["D" + c]))] + [f"{sg(r['diff'])} ({f(r.se_diff)})"]) + r" \\")
    if k != ICU[-1][0]: tab.append(r"\addlinespace")
open(f"{OUT}/tab_root_icu.tex", "w").write("\n".join(tab) + "\n"); I.to_csv(f"{RES}/icu/root/summary_icu_root.csv", index=False, float_format="%.6f")
hi, lo = P[P.level > P.root], P[P.level < P.root]; a, b = (P[(P.set == s) & (P.K == 6)].iloc[0] for s in ("CF_t1first_g2", "CF_none_g2"))
F.update(riDiffC=(P.Cq - P.Cr).abs().max(), riMaxSE=P[["SEg", "SEq", "SEr", "SEi"]].max().max(), riHiGain=(hi.Dq - hi.Dr).max(), riLoLoss=(lo.Dr - lo.Dq).max(), riTQ=a.Dq, riTR=a.Dr, riTdiff=a["diff"], riTse=a.se_diff, riNQ=b.Dq, riNR=b.Dr)
A = I.assign(hi=I.level > I.root, less=I.Dr < I.Dq)
N = dict(riHiN=len(hi), riHiWins=int((hi.Dr < hi.Dq).sum()), riLoN=len(lo), riLoWins=int((lo.Dr < lo.Dq).sum()), riRoot=round(a.root), riTlev=round(a.level), riNlev=round(b.level), riGbest=int((P.Dg < P[["Dq", "Dr", "Di"]].min(axis=1)).sum()),
         riHiMin=int(A[A.hi].groupby(["repetitions", "model"]).less.sum().min()), riInfWorst=int((P[P.K == 6].Di > P[P.K == 6][["Dg", "Dq", "Dr"]].max(axis=1)).sum()))
print(A.groupby(["repetitions", "model", "hi"]).agg(cells=("less", "size"), root_smaller=("less", "sum"), max_gain=("Dq", lambda v: (v - A.loc[v.index, "Dr"]).max()), max_loss=("Dq", lambda v: (A.loc[v.index, "Dr"] - v).max())).round(4).to_string())
open(f"{OUT}/root_facts.tex", "w").write("".join(f"\\newcommand{{\\{a}}}{{{b:.3f}}}\n" for a, b in F.items()) + "".join(f"\\newcommand{{\\{a}}}{{{b}}}\n" for a, b in N.items()))
