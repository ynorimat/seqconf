"""summarise_icu_root.py OUT REFS -- check against the published rows, summary.csv, report.md"""
import glob, os, sys
import numpy as np, pandas as pd
OUT, REFS = sys.argv[1:3]; lines = []
SET = [("CF_none_g1", "none, gamma 1"), ("CF_none_g2", "none, gamma 2"), ("CF_t1first_g1", "treatment 1 first, gamma 1"), ("CF_t1first_g2", "treatment 1 first, gamma 2")]
def say(s=""): lines.append(s)
R = []; say("# Truncation level sqrt(n), intensive-care benchmark\n")
for k, lab in SET:
    p = f"{OUT}/{k}.csv"
    if not os.path.exists(p): continue
    d = pd.read_csv(p, dtype=str, keep_default_na=False); o = pd.read_csv(f"{REFS}/{k}.csv.gz", dtype=str, keep_default_na=False)
    m = d.merge(o, on=["rep", "K", "method"], suffixes=("", "_o")); cols = [c for c in o.columns if c not in ("rep", "K", "method")]
    same = np.logical_and.reduce([(m[c] == m[c + "_o"]).to_numpy() for c in cols]) if len(m) else np.array([])
    want = int(o.rep.isin(d.rep).sum()); say(f"- {lab}: repetitions {d.rep.nunique()}, published rows compared {len(m)} of {want}, identical {int(same.sum())}")
    x = d[["rep", "K", "method", "coverage", "width_cm", "frac_inf"]].copy()
    for c in ("rep", "K", "coverage", "width_cm", "frac_inf"): x[c] = pd.to_numeric(x[c], errors="coerce")
    x["setting"] = k; R.append(x)
R = pd.concat(R, ignore_index=True); td = lambda v: float(np.sqrt(np.mean((v - .9) ** 2))); S = []
KIND = {"gcomp": "gcomp_{}_alg1", "q99": "dr_{}_alg1", "root": "dr_{}_root", "inf": "dr_{}_inf_alg1"}
for nm, q in (("0-49", R[R.rep < 50]), ("all", R)):
    for (s, K), g in q.groupby(["setting", "K"], sort=False):
        w = g.pivot(index="rep", columns="method", values="coverage"); v = g.pivot(index="rep", columns="method", values="width_cm"); f = g.pivot(index="rep", columns="method", values="frac_inf")
        for mod in ("sel", "tr", "tr2"):
            a = {c: w[t.format(mod)] for c, t in KIND.items()}; dd = (a["q99"] - .9).abs() - (a["root"] - .9).abs()
            r = dict(repetitions=nm, setting=s, K=K, model=mod, reps=len(w), level_median=w["trunc_level"].median(), abs_dev_q99_minus_root=dd.mean(), se=dd.sem())
            for c, t in KIND.items(): r[f"cov_{c}"] = a[c].mean(); r[f"td_{c}"] = td(a[c]); r[f"width_{c}"] = (v[t.format(mod)] / v["oracle"]).mean(); r[f"whole_{c}"] = f[t.format(mod)].mean()
            S.append(r)
S = pd.DataFrame(S); S.to_csv(f"{OUT}/summary.csv", index=False, float_format="%.6f")
for nm in ("0-49", "all"):
    for mod in ("sel", "tr", "tr2"):
        say(f"\n## Repetitions {nm}, outcome model {mod}: coverage / typical deviation\n"); say("| setting | K | median level | g-computation | 0.99 quantile | sqrt n | no truncation | abs. deviation, quantile - sqrt n (SE) |"); say("|" + "---|" * 8)
        for _, r in S[(S.repetitions == nm) & (S.model == mod)].iterrows():
            say(f"| {dict(SET)[r.setting]} | {r.K} | {r.level_median:.1f} | " + " | ".join(f"{r['cov_' + c]:.3f} / {r['td_' + c]:.3f}" for c in KIND) + f" | {r.abs_dev_q99_minus_root:+.4f} ({r.se:.4f}) |")
open(f"{OUT}/report.md", "w", encoding="utf-8").write("\n".join(lines) + "\n"); print("\n".join(lines[:8]))
