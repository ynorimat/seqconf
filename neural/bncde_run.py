"""bncde_run.py -- BNCDE part of prespec_neural_20261224.md (Hess et al. 2024; public code, commit 2f926a0, model class unmodified).

python bncde_run.py train   WORK POL K        one model per policy and horizon; writes WORK/bncde_{POL}_{K}.pt, checkpoints every epoch
python bncde_run.py predict WORK POL K TARGET R0 R1     5% and 95% quantiles of the posterior predictive distribution of the diameter
BNCDE_DIR: clone of https://github.com/konstantinhess/Bayesian-Neural-CDE
"""
import os, sys, time, math
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("BNCDE_DIR", os.path.join(HERE, "Bayesian-Neural-CDE")))
import calib
from src.models.bncde_model import BNCDE
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(DEV)
HP = dict(hidden_size=8, sd_diffusion=0.001, drift_layers=[16, 64, 64, 64, 16], intensity_weighting=False, control_size=7, treatment_size=4,
          interpolation_method="spline", learning_rate=1e-4, method="euler")            # paper, Supplement H, and bncde_hyperparam.yml
BATCH, MAX_EPOCHS, PATIENCE, MC_TRAIN, MC_PRED = 64, 500, 10, 10, 100
LV = lambda v: np.log(np.maximum(v, 1e-6))


def arrays(u, T0, scal, first=None):
    """x: days 0 .. T0 with (log volume, type, number of observations so far, one-hot treatment of the day); first: replaces the treatment on
    day T0 by the target's first action. Everything standardised with the training means and standard deviations, as in the public code."""
    n = len(u["V"]); a = u["A"][:, :T0 + 1].copy()
    if first is not None:
        a[:, T0] = first
    x = np.concatenate([LV(u["V"][:, :T0 + 1])[..., None], np.repeat(u["type"][:, None, None], T0 + 1, 1),
                        np.repeat(np.arange(1, T0 + 2)[None, :, None], n, 0), np.eye(4)[a]], 2).astype(np.float64)
    if scal is None:
        m = x.reshape(-1, 7).mean(0); s = x.reshape(-1, 7).std(0); scal = (m, np.where(s > 0, s, 1.0))
    return (x - scal[0]) / scal[1], scal


def onehot(a, scal):
    return (np.eye(4)[a] - scal[0][3:]) / scal[1][3:]


def tens(z):
    return torch.tensor(np.asarray(z), dtype=torch.float32, device=DEV)


def dataset(u, T0, K, scal=None):
    x, scal = arrays(u, T0, scal)
    v = u["V"][:, T0 + K]; keep = v > 0                       # recovered patients have no log volume (they are rare)
    y = (LV(v) - scal[0][0]) / scal[1][0]
    y5 = np.zeros((len(x), 1, 5)); y5[:, 0, K - 1] = y
    tr = onehot(u["A"][:, :T0 + K], scal)
    return [tens(z[keep]) for z in (x, y5, tr)] + [torch.ones(int(keep.sum()), 1, 5)], scal


def train(work, pol, K, max_epochs=MAX_EPOCHS, limit=None, seed=0):
    out, ck = f"{work}/bncde_{pol}_{K}.pt", f"{work}/bncde_{pol}_{K}.ckpt"
    if os.path.exists(out):
        return
    u, h = calib.read_full(f"{work}/train_{pol}/full_r000.bin"); T0 = h["T0"]
    cut = lambda d, m: {k: v[:m] for k, v in d.items()}
    tr, scal = dataset(cut(u["train"], limit), T0, K); va, _ = dataset(cut(u["nuis"], min(2000, limit or 2000)), T0, K, scal)
    torch.manual_seed(seed)
    model = BNCDE(mc_samples=MC_TRAIN, prediction_window=K, **HP).to(DEV)
    opt = model.configure_optimizers(); best, bad, state, ep0, spent = math.inf, 0, None, 0, 0.0
    if os.path.exists(ck):
        c = torch.load(ck, map_location=DEV, weights_only=False); model.load_state_dict(c["model"], strict=False); opt.load_state_dict(c["opt"])
        best, bad, state, ep0, spent = c["best"], c["bad"], c["state"], c["epoch"] + 1, c["spent"]
    n = len(tr[0]); rng = np.random.default_rng(1000 + seed)
    for _ in range(ep0):
        rng.permutation(n)
    own = lambda sd: {k: v.detach().clone() for k, v in sd.items() if not k.startswith("z_field")}
    for ep in range(ep0, max_epochs):
        if bad >= PATIENCE:
            break
        t = time.time(); perm = rng.permutation(n); model.train(); tl = 0.0
        for i in range(0, n, BATCH):
            b = torch.as_tensor(perm[i:i + BATCH], device=DEV)
            loss = model._common_step([z[b] for z in tr])[0]
            opt.zero_grad(); loss.backward(); opt.step(); tl += float(loss.detach())
        model.eval(); vl = 0.0
        with torch.no_grad():
            for i in range(0, len(va[0]), 512):
                vl += float(model._common_step([z[i:i + 512] for z in va])[0])
        spent += time.time() - t
        if vl < best:
            best, bad, state = vl, 0, own(model.state_dict())
        else:
            bad += 1
        torch.save(dict(model=own(model.state_dict()), opt=opt.state_dict(), best=best, bad=bad, state=state, epoch=ep, spent=spent), ck + ".tmp"); os.replace(ck + ".tmp", ck)
        print(f"{pol} K={K} epoch {ep + 1}: train {tl / n:.4f} validation {vl / len(va[0]):.4f} best {best / len(va[0]):.4f} ({time.time() - t:.0f} s, total {spent / 3600:.2f} h)", flush=True)
    torch.save(dict(state=state, scal=scal, K=K, pol=pol, epochs=ep0 if ep0 >= max_epochs else ep, hours=spent / 3600, best=best / len(va[0])), out)


@torch.no_grad()
def predict_units(model, u, T0, K, tgt, scal, batch=1000, draws=20, seed=0):
    """quantiles [2, n] of the diameter: equal mixture of the MC_PRED normal components, by sampling"""
    x, _ = arrays(u, T0, scal, first=tgt[0]); n = len(x)
    tr = np.repeat(onehot(np.array([0] * T0 + tgt[:K]), scal)[None], n, 0)
    out = np.zeros((2, n)); g = torch.Generator(DEV).manual_seed(seed)
    for i in range(0, n, batch):
        m = min(batch, n - i); d = torch.zeros(m, 1, 5)
        _, mu, sg, _, _ = model._common_step([tens(x[i:i + m]), d, tens(tr[i:i + m]), torch.ones(m, 1, 5)])
        mu, sg = mu.reshape(MC_PRED, m), sg.reshape(MC_PRED, m)
        s = (mu[None] + sg[None] * torch.randn((draws, MC_PRED, m), generator=g, device=DEV)).reshape(-1, m) * float(scal[1][0]) + float(scal[0][0])
        out[:, i:i + m] = torch.quantile(s, torch.tensor([.05, .95], device=DEV), dim=0).cpu().numpy()
    return calib.diam(np.minimum(np.exp(out), calib.VMAX))


def predict(work, pol, K, target, r0, r1):
    c = torch.load(f"{work}/bncde_{pol}_{K}.pt", map_location=DEV, weights_only=False)
    model = BNCDE(mc_samples=MC_PRED, prediction_window=K, **HP).to(DEV); model.load_state_dict(c["state"], strict=False); model.eval()
    for r in range(r0, r1):
        f = f"{work}/bncde_pred/{pol}_{target}_K{K}_r{r:03d}.npz"; os.makedirs(os.path.dirname(f), exist_ok=True)
        if os.path.exists(f):
            continue
        t = time.time(); u, h = calib.read_full(f"{work}/eval_{pol}_{target}/full_r{r:03d}.bin"); tgt = calib.target_actions(h["target"], h["KM"])
        on, _ = calib.follow(u["nuis"], tgt, 1); fol = np.where(on[:, 0])[0]; torch.manual_seed(10000 * K + r)
        q = {}
        for s, idx in (("nuis", fol), ("cal", None), ("test", None)):
            sub = u[s] if idx is None else {k: v[idx] for k, v in u[s].items()}
            p = predict_units(model, sub, h["T0"], K, tgt, c["scal"], seed=r)
            if idx is not None:
                z = np.zeros((2, len(u[s]["d"]))); z[:, idx] = p; p = z
            q[s] = p.astype(np.float32)
        np.savez(f[:-4] + "_tmp.npz", **q); os.replace(f[:-4] + "_tmp.npz", f)
        print(f"{pol} {target} K={K} rep {r}: {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        predict(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]), int(sys.argv[7]))
