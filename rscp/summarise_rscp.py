"""summarise_rscp.py RAW_DIR RSCP_DIR PUBLISHED_RAW_DIR OUT.csv -- checks the comparison run against the published rows and summarises it."""
import glob, sys
import numpy as np, pandas as pd
SETS = ["E1_A_none", "E1_A_radio1", "E1_B_none", "E1_B_radio1"]
NM = {"dr_hist_trunc": ("hist", "est", "ours"), "dr_hist": ("hist", "est", "ours_untrunc"), "gcomp_hist": ("hist", "est", "gcomp"),
      "dr_sim_trunc": ("sim", "est", "ours"), "dr_sim": ("sim", "est", "ours_untrunc"), "gcomp_sim": ("sim", "est", "gcomp"),
      "dr_hist_badpi_trunc": ("hist", "badpi", "ours"), "dr_hist_badpi": ("hist", "badpi", "ours_untrunc")}


def read(d, k, **kw):
    fs = sorted(glob.glob(f"{d}/{k}_*.csv")) or [f"{d}/{k}.csv"]
    return pd.concat([pd.read_csv(f, **kw) for f in fs])


def load(raw_dir, rscp_dir, pub_dir):
    R = []
    for k in SETS:
        raw = read(raw_dir, k, dtype=str, keep_default_na=False)
        if pub_dir:
            old = pd.read_csv(f"{pub_dir}/{k}.csv", dtype=str, keep_default_na=False)
            m = raw.merge(old, on=["rep", "K", "method"], suffixes=("", "_o"))
            cols = [c for c in old.columns if c not in ("rep", "K", "method")]
            print(k, "repetitions", raw.rep.nunique(), "rows compared", len(m), "cells differing", int(sum((m[c] != m[c + "_o"]).sum() for c in cols)))
        r = raw[["rep", "K", "method", "coverage", "width_cm", "flag", "ess_true"]].apply(lambda c: c if c.name == "method" else pd.to_numeric(c, errors="coerce"))
        orc = r[r.method == "oracle"].set_index(["rep", "K"]).width_cm
        a = r[r.method.isin(NM)].copy(); a[["model", "weights", "method"]] = [NM[x] for x in a.method]
        b = read(rscp_dir, k)[["rep", "K", "model", "weights", "method", "coverage", "width_cm", "flag", "B", "L", "s0", "gcomp_at_s0", "ess_true"]]
        x = pd.concat([a, b]); x["ratio"] = [w / orc[(p, q)] for w, p, q in zip(x.width_cm, x.rep, x.K)]; x["setting"] = k; R.append(x)
    R = pd.concat(R, ignore_index=True); R["whole"] = (R.flag == 2).astype(float)
    return R


def main():
    R = load(*sys.argv[1:4])
    T = R.groupby(["setting", "model", "weights", "method", "K"]).agg(reps=("rep", "nunique"), coverage=("coverage", "mean"), se=("coverage", "sem"), whole=("whole", "mean"),
         ratio=("ratio", "mean"), B_median=("B", "median"), L_median=("L", "median"), gcomp_at_s0=("gcomp_at_s0", "mean"), ess_true=("ess_true", "mean")).reset_index()
    T.to_csv(sys.argv[4], index=False, float_format="%.5f")
    t = T[(T.method == "rscp") & (T.weights == "true")]
    print("check 2: RSCP with true weights, smallest mean coverage %.4f (needed 0.895)" % t.coverage.min())
    t = T[T.method.isin(["rscp", "rscp_trunc"])]
    print("check 4: mean g-computation value at s0 between %.3f and %.3f (needed 0.88 to 0.92)" % (t.gcomp_at_s0.min(), t.gcomp_at_s0.max()))


if __name__ == "__main__":
    main()
