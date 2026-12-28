"""run_gnet.py -- G-Net part of prespec_neural_20261224.md.
python run_gnet.py train  WORK            train five networks per policy (WORK/train_A, WORK/train_B hold full_r000.bin)
python run_gnet.py eval   WORK OUT POL TARGET R0 R1     repetitions R0 .. R1-1 (WORK/eval_POL_TARGET/full_rNNN.bin)
"""
import os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import calib, gnet
torch.set_num_threads(int(os.environ.get("NT", "2")))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
HID, NSEED, M_INT, M_Q = 32, 5, 200, 100


def train(work, pols="AB"):
    for p in pols:
        u, h = calib.read_full(f"{work}/train_{p}/full_r000.bin")
        va = {k: v[:2000] for k, v in u["nuis"].items()}
        for s in range(NSEED):
            f = f"{work}/gnet_{p}_{s}.pt"
            if os.path.exists(f):
                continue
            t = time.time()
            net = gnet.train_gnet(u["train"], va, s, h["T0"], h["KM"], hidden=HID, device=DEV, log=True)
            torch.save({"sd": net.state_dict(), "arm": net.arm}, f); print(p, s, f"{time.time() - t:.0f} s", flush=True)


def load(work, p, s, by_arm):
    d = torch.load(f"{work}/gnet_{p}_{s}.pt", map_location=DEV)
    net = gnet.GNet(HID).to(DEV); net.res = d["sd"]["res"].clone(); net.load_state_dict(d["sd"]); net.arm = d["arm"]; net.by_arm = by_arm
    return net.eval()


def one(work, p, target, rep):
    u, h = calib.read_full(f"{work}/eval_{p}_{target}/full_r{rep:03d}.bin")
    T0, KM = h["T0"], h["KM"]; tgt = calib.target_actions(h["target"], KM); rows = []
    on1, _ = calib.follow(u["nuis"], tgt, 1); fol = np.where(on1[:, 0])[0]          # nuisance units that can be followers
    onc, _ = calib.follow(u["cal"], tgt, KM)
    for v, by_arm in (("G1", False), ("G2", True), ("G3", True)):
        net = [load(work, p, s, True) for s in range(NSEED)] if v == "G3" else load(work, p, rep % NSEED, by_arm)
        gen = torch.Generator(DEV).manual_seed(100000 * (1 + "AB".index(p)) + 1000 * h["target"] + 10 * rep + int(v[1]))
        q = {}
        for s, idx in (("nuis", fol), ("cal", np.arange(len(onc))), ("test", np.arange(h["nt"]))):
            if v == "G3" and s != "test":
                continue
            z = np.zeros((2, len(u[s]["d"]), KM))
            z[:, idx] = np.quantile(gnet.simulate(net, u[s], idx, 0, tgt, T0, KM, M_INT, gen, DEV), [.05, .95], axis=2)
            q[s] = z
        sims = {}
        if v != "G3":
            for k in range(KM):
                idx = np.arange(len(onc)) if k == 0 else np.where(onc[:, k - 1] & (k < u["cal"]["absf"]))[0]
                sims[k] = (idx, gnet.simulate(net, u["cal"], idx, k, tgt, T0, KM, M_Q, gen, DEV)) if len(idx) else (idx, np.zeros((0, KM - k, M_Q)))
        for K in range(1, KM + 1):
            c = {s: q[s][:, :, K - 1].mean(0) for s in q}; w = {s: q[s][1, :, K - 1] - q[s][0, :, K - 1] for s in q}
            base = dict(policy=p, target=target, rep=rep, K=K, variant=v)
            cov, wd, sc = calib.evaluate(u, K, c["test"], w["test"], 0.5)
            rows.append(dict(base, method="own", q=0.5, coverage=cov, width=wd, score=sc))
            if v == "G3":
                continue
            o = calib.calibrate(u, tgt, K, c, w, lambda k: (sims[k][0], sims[k][1][:, K - 1 - k]))
            if o is None:
                continue
            for m in ("gcomp", "dr", "dr_trunc", "ipw", "split"):
                cov, wd, sc = calib.evaluate(u, K, c["test"], w["test"], o["q"][m])
                rows.append(dict(base, method=m, q=o["q"][m], coverage=cov, width=wd, score=sc, ess=o["ess_true"], followers=o["followers"], L=o["L"]))
    return rows


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], *(sys.argv[3:4] or ["AB"]))
    else:
        work, out, p, target, r0, r1 = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), int(sys.argv[7])
        os.makedirs(out, exist_ok=True)
        for r in range(r0, r1):
            f = f"{out}/gnet_{p}_{target}_r{r:03d}.csv"
            if os.path.exists(f):
                continue
            t = time.time(); d = pd.DataFrame(one(work, p, target, r)); d.to_csv(f + ".tmp", index=False); os.replace(f + ".tmp", f)
            print(p, target, r, f"{time.time() - t:.0f} s", flush=True)
