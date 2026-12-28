"""rare_check.py WORK RAW.csv OUT.csv [REPS] -- post hoc: coverage at K = 1 of the G-Net intervals, before and after calibration, among test patients
whose true probability of the planned first treatment is below and above 1% (radiotherapy first). The thresholds are those of the main run (RAW);
the intervals are simulated again with a random stream of their own."""
import sys, os
import numpy as np, pandas as pd, torch
import calib, gnet, run_gnet as rg
work, raw, out = sys.argv[1], pd.read_csv(sys.argv[2]), sys.argv[3]; R = int(sys.argv[4]) if len(sys.argv) > 4 else 50
q = raw[(raw.K == 1) & (raw.target == "radio1")].set_index(["policy", "rep", "variant", "method"]).q
rows = []
for p in "AB":
    for r in range(R):
        u, h = calib.read_full(f"{work}/eval_{p}_radio1/full_r{r:03d}.bin"); te = u["test"]; tgt = calib.target_actions(h["target"], 1)
        pi = (1 - te["pc"][:, 0]) * te["pr"][:, 0]; y = te["dcf"][:, 0]
        for v, arm in (("G1", False), ("G2", True)):
            net = rg.load(work, p, r % rg.NSEED, arm); gen = torch.Generator().manual_seed(777000 + 10 * r + int(v[1]) + ("AB".index(p)) * 10**6)
            z = np.quantile(gnet.simulate(net, te, np.arange(len(y)), 0, tgt, h["T0"], 1, rg.M_INT, gen), [.05, .95], axis=2)[:, :, 0]
            c, w = z.mean(0), np.maximum(z[1] - z[0], calib.W_MIN); s = np.abs(y - c) / w
            for m, t in (("own", .5), ("gcomp", q[(p, r, v, "gcomp")]), ("dr_trunc", q[(p, r, v, "dr_trunc")])):
                rows.append(dict(policy=p, rep=r, variant=v, method=m, share_rare=(pi < .01).mean(), cov_all=(s <= t).mean(), cov_rare=(s[pi < .01] <= t).mean(), cov_rest=(s[pi >= .01] <= t).mean()))
pd.DataFrame(rows).to_csv(out, index=False)
