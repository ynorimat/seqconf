"""make_root_table.py RESULTS OUT_TABS -- the truncation level sqrt(n) (Appendix C.14, Table 29): tab_root.tex and root_facts.tex.
All methods use the first grid crossing of Algorithm 1 as stated. The rows of the rounded percentile level must equal those of results/algorithm1."""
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
open(f"{OUT}/root_facts.tex", "w").write("".join(f"\\newcommand{{\\{a}}}{{{b:.3f}}}\n" for a, b in F.items()))
T.to_csv(f"{RES}/root_level/summary_root.csv", index=False, float_format="%.6f")
