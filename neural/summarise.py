"""summarise.py RAW.csv ... -- means per cell and the pre-specified criteria N1-N3 (prespec_neural_20261224.md)."""
import sys
import pandas as pd
d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])
cell = ["variant", "policy", "target", "K"]
ess = d[d.method == "dr_trunc"].groupby(cell).ess.mean()
t = d.groupby(cell + ["method"]).agg(coverage=("coverage", "mean"), se=("coverage", "sem"), width=("width", "mean"), score=("score", "mean"), reps=("rep", "nunique"),
                                     whole=("width", lambda x: int(x.isna().sum()))).reset_index()
t.to_csv("neural_summary.csv", index=False)
p = t.pivot_table(index=cell, columns="method", values="coverage")
p["ess"] = ess
pd.set_option("display.width", 200); print(p[[c for c in ("own", "split", "ipw", "gcomp", "dr", "dr_trunc", "ess") if c in p]].round(3).to_string())
for v, x in p.groupby("variant"):
    x = x[x.own.notna()]; print(f"\n{v}: {len(x)} cells"); own = (x.own - .9).abs(); print(f"  N1 largest |coverage - 0.90| of the model's own interval: {own.max():.3f} -> {'met' if own.max() > .05 else 'not met'}")
    if "dr_trunc" in x and x.dr_trunc.notna().any():
        y = x[x.dr_trunc.notna()]; o = (y.own - .9).abs(); c = (y.dr_trunc - .9).abs(); e = y.ess >= 50; k = int((c[e] <= .02).sum())
        print(f"  N2 calibrated within 0.02 where ESS >= 50: {k} of {int(e.sum())} -> {'met' if k >= .8 * e.sum() else 'not met'}")
        print(f"  N3 mean |coverage - 0.90| over {len(y)} cells: own {o.mean():.3f}, calibrated {c.mean():.3f} -> {'met' if c.mean() < o.mean() else 'not met'}")
