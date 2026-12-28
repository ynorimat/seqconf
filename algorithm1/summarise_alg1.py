"""summarise_alg1.py RAW_DIR PUBLISHED_RAW_DIR OUT.csv -- Algorithm 1 exactly as stated (rounded level, running maximum, no interpolation).
RAW_DIR holds one CSV per setting. With PUBLISHED_RAW_DIR it first checks that every row of the methods already published is identical."""
import sys
import numpy as np, pandas as pd
SETS = ["E1_A_none", "E1_A_radio1", "E1_B_none", "E1_B_radio1"]
R = []
for k in SETS:
    raw = pd.read_csv(f"{sys.argv[1]}/{k}.csv", dtype=str, keep_default_na=False)
    if sys.argv[2]:
        old = pd.read_csv(f"{sys.argv[2]}/{k}.csv", dtype=str, keep_default_na=False)
        m = raw.merge(old, on=["rep", "K", "method"], suffixes=("", "_o"))
        cols = [c for c in old.columns if c not in ("rep", "K", "method")]
        print(k, "repetitions", raw.rep.nunique(), "rows compared", len(m), "cells differing", int(sum((m[c] != m[c + "_o"]).sum() for c in cols)))
    r = raw[["rep", "K", "method", "coverage", "width_cm", "flag"]].apply(lambda c: c if c.name == "method" else pd.to_numeric(c, errors="coerce"))
    orc = r[r.method == "oracle"].set_index(["rep", "K"]).width_cm
    x = r[r.method.isin(["dr_hist_trunc", "dr_hist_alg1", "dr_sim_trunc", "dr_sim_alg1"])].copy()
    x["ratio"] = [w / orc[(p, q)] for w, p, q in zip(x.width_cm, x.rep, x.K)]
    x["setting"] = k; x["model"] = x.method.str.split("_").str[1]; x["version"] = np.where(x.method.str.endswith("alg1"), "stated", "default"); R.append(x)
R = pd.concat(R, ignore_index=True); R["whole"] = (R.flag == 2).astype(float)
g = ["setting", "model", "K"]
w = R.pivot_table(index=g + ["rep"], columns="version", values="coverage").reset_index(); w["d"] = w.stated - w.default
D = w.groupby(g).d.agg(diff="mean", diff_se="sem", diff_min="min", diff_max="max").reset_index()
T = R.groupby(g + ["version"]).agg(reps=("rep", "nunique"), coverage=("coverage", "mean"), se=("coverage", "sem"), sd=("coverage", "std"), low=("coverage", "min"),
      whole=("whole", "mean"), ratio=("ratio", "mean")).reset_index().merge(D, on=g)
T.to_csv(sys.argv[3], index=False, float_format="%.6f")
print("largest / smallest mean difference in coverage (stated - default): %.4f / %.4f" % (D["diff"].max(), D["diff"].min()))
