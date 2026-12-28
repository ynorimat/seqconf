"""summarise_icu_alg1.py OUT REFS -- checks and tables of prespec_icu_alg1_20261228.md; writes OUT/summary.csv and OUT/report.md."""
import os, sys
import numpy as np, pandas as pd
OUT, REFS = sys.argv[1:3]
SET = [("CF_none_g1", "none, gamma 1"), ("CF_none_g2", "none, gamma 2"), ("CF_t1first_g1", "treatment 1 first, gamma 1"), ("CF_t1first_g2", "treatment 1 first, gamma 2")]
SET = [s for s in SET if os.path.exists(f"{OUT}/{s[0]}.csv")]; lines = []
def say(*x): lines.append(" ".join(map(str, x)))
def tab(d): say("\n| " + " | ".join(map(str, d.columns)) + " |\n|" + "---|" * d.shape[1]); [say("| " + " | ".join(map(str, r)) + " |") for r in d.values.tolist()]; say("")
say("# Intensive-care benchmark: Algorithm 1 as stated, RSCP, patients with little overlap\n\n## Checks\n")
R = []
for k, _ in SET:
    new = pd.read_csv(f"{OUT}/{k}.csv", dtype=str, keep_default_na=False); old = pd.read_csv(f"{REFS}/{k}.csv", dtype=str, keep_default_na=False)
    m = old.merge(new, on=["rep", "K", "method"], suffixes=("_o", "")); cols = [c for c in old.columns if c not in ("rep", "K", "method")]
    d = sum((m[c] != m[c + "_o"]).to_numpy() for c in cols); dc = (pd.to_numeric(m.coverage, errors="coerce") - pd.to_numeric(m.coverage_o, errors="coerce")).abs().max()
    say(f"- {k}: {new.rep.nunique()} repetitions; {len(m)} published rows compared, {int((d > 0).sum())} differ, largest difference in coverage {dc:.5f}")
    x = new[["rep", "K", "method", "coverage", "width_cm", "frac_inf", "flag"]].copy()
    for c in x.columns.drop("method"): x[c] = pd.to_numeric(x[c], errors="coerce")
    o = x[x.method == "oracle"].set_index(["rep", "K"]).width_cm; x["ratio"] = x.width_cm / pd.MultiIndex.from_frame(x[["rep", "K"]]).map(o).to_numpy(); x["setting"] = k; R.append(x)
R = pd.concat(R, ignore_index=True); R = R[~R.method.str.startswith(("ba_", "B_", "sd_", "trunc_level", "sel_is"))]; S = []
for nm, q in (("0-49", R[R.rep < 50]), ("all", R)):
    t = q.groupby(["setting", "K", "method"]).agg(reps=("rep", "nunique"), coverage=("coverage", "mean"), se=("coverage", "sem"), sd=("coverage", "std"), low=("coverage", "min"), whole=("frac_inf", "mean"), ratio=("ratio", "mean")).reset_index()
    t.insert(0, "repetitions", nm); S.append(t)
S = pd.concat(S, ignore_index=True)
P = R[R.method.isin(["dr_sel_trunc", "dr_sel_alg1"])].pivot_table(index=["setting", "K", "rep"], columns="method", values="coverage").reset_index(); P["d"] = P.dr_sel_alg1 - P.dr_sel_trunc
S.to_csv(f"{OUT}/summary.csv", index=False, float_format="%.6f")
X = S.set_index(["repetitions", "setting", "K", "method"]); lab = dict(SET)
t = S[(S.method == "rscp_sel_true") & (S.repetitions == "all")]; say(f"- RSCP with the true weights: smallest mean coverage {t.coverage.min():.4f} (needed 0.895)")
say("\n## 1. Algorithm 1 as stated, against the default calibration\n"); T = []
for nm in ("0-49", "all"):
    p = P[P.rep < 50] if nm == "0-49" else P
    for (s, K), g in p.groupby(["setting", "K"], sort=False):
        u, v = X.loc[(nm, s, K, "dr_sel_trunc")], X.loc[(nm, s, K, "dr_sel_alg1")]
        T.append([nm, lab[s], K, f"{u.coverage:.3f}", f"{v.coverage:.3f}", f"{g.d.mean():+.4f} ({g.d.sem():.4f})", f"{100 * u.whole:.0f} / {100 * v.whole:.0f}", f"{u.ratio:.2f} / {v.ratio:.2f}"])
T = pd.DataFrame(T, columns=["repetitions", "setting", "K", "default", "as stated", "difference (SE)", "whole line %", "width / oracle"]); tab(T)
say("## 2. RSP and RSCP (repetitions 0-49)\n"); T = []; good = dict.fromkeys(("dr_sel_trunc", "rsp_sel", "rscp_sel", "rscp_sel_trunc"), 0); cells = 0
for s, _ in SET:
    for K in sorted(S[(S.setting == s)].K.unique()):
        r = [X.loc[("0-49", s, K, m)] for m in good]; cells += 1
        for m, q in zip(good, r): good[m] += abs(q.coverage - .9) <= .02 and q.whole <= .05
        T.append([lab[s], K] + [f"{q.coverage:.3f}" for q in r] + [f"{100 * q.whole:.0f}" for q in r] + [f"{q.ratio:.2f}" if q.whole <= .5 else "--" for q in r])
n4 = ["ours", "RSP", "RSCP", "RSCP_L"]; tab(pd.DataFrame(T, columns=["setting", "K"] + n4 + ["whole % " + c for c in n4] + ["width " + c for c in n4]))
say("Within 0.02 of 0.90 and at most 5% whole lines: " + ", ".join(f"{c} {good[m]} of {cells}" for c, m in zip(n4, good)))
say("\n## 3. Coverage among the 20% of patients least likely to follow the sequence / the others (repetitions 0-49)\n"); T = []
M = ["baseW", "ipw", "gcomp_sel", "dr_sel_trunc", "dr_sel_alg1", "rscp_sel_trunc", "wcp_oracle", "oracle"]
for s, _ in SET:
    for K in sorted(S[(S.setting == s)].K.unique()):
        T.append([lab[s], K] + [f"{X.loc[('0-49', s, K, m + '@low')].coverage:.3f} / {X.loc[('0-49', s, K, m + '@high')].coverage:.3f}" for m in M])
tab(pd.DataFrame(T, columns=["setting", "K"] + M))
open(f"{OUT}/report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines[:12]))
