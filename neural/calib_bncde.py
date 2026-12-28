"""calib_bncde.py WORK OUT R0 R1 [K ...] -- own interval of BNCDE and its calibration (prespec_neural_20261224.md)."""
import os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib, gnet, run_gnet
DEV = run_gnet.DEV


def one(work, nets, p, target, rep, Ks):
    u, h = calib.read_full(f"{work}/eval_{p}_{target}/full_r{rep:03d}.bin"); T0, KM = h["T0"], h["KM"]; tgt = calib.target_actions(h["target"], KM)
    onc, _ = calib.follow(u["cal"], tgt, KM); net = run_gnet.load(nets, p, rep % run_gnet.NSEED, True)          # outcome model: G2
    gen = torch.Generator(DEV).manual_seed(700000 * (1 + "AB".index(p)) + 1000 * h["target"] + rep); sims, rows = {}, []
    for k in range(KM):
        idx = np.arange(len(onc)) if k == 0 else np.where(onc[:, k - 1] & (k < u["cal"]["absf"]))[0]
        sims[k] = (idx, gnet.simulate(net, u["cal"], idx, k, tgt, T0, KM, run_gnet.M_Q, gen, DEV)) if len(idx) else (idx, np.zeros((0, KM - k, run_gnet.M_Q)))
    for K in Ks:
        f = f"{work}/bncde_pred/{p}_{target}_K{K}_r{rep:03d}.npz"
        if not os.path.exists(f):
            continue
        q = dict(np.load(f)); c = {s: q[s].astype(float).mean(0) for s in q}; w = {s: (q[s][1] - q[s][0]).astype(float) for s in q}
        base = dict(policy=p, target=target, rep=rep, K=K, variant="BNCDE")
        cov, wd, sc = calib.evaluate(u, K, c["test"], w["test"], 0.5); rows.append(dict(base, method="own", q=0.5, coverage=cov, width=wd, score=sc))
        o = calib.calibrate(u, tgt, K, c, w, lambda k: (sims[k][0], sims[k][1][:, K - 1 - k]))
        if o is None:
            continue
        for m in ("gcomp", "dr", "dr_trunc", "ipw", "split"):
            cov, wd, sc = calib.evaluate(u, K, c["test"], w["test"], o["q"][m])
            rows.append(dict(base, method=m, q=o["q"][m], coverage=cov, width=wd, score=sc, ess=o["ess_true"], followers=o["followers"], L=o["L"]))
    return rows


if __name__ == "__main__":
    work, out, r0, r1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); Ks = [int(x) for x in sys.argv[5:]] or [1, 3, 5]
    nets = os.environ.get("NETS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "nets")); os.makedirs(out, exist_ok=True); rows = []
    for p in "AB":
        for t in ("none", "radio1"):
            for r in range(r0, r1):
                if os.path.exists(f"{work}/eval_{p}_{t}/full_r{r:03d}.bin"):
                    rows += one(work, nets, p, t, r, Ks)
            print("calibrated", p, t, flush=True)
    pd.DataFrame(rows).to_csv(f"{out}/bncde_raw.csv", index=False)
