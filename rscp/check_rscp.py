"""check_rscp.py -- two checks of the adaptation of RSCP (needs numpy, pandas and gcc). usage: python check_rscp.py WORK
1. A discrete two-stage example with known propensities and wrong outcome regressions: coverage must be at least 0.90.
2. RSCP written a second time in Python (one-day outcome model, own random numbers) against seqconf_main_v9.c in three repetitions."""
import os, subprocess, sys
import numpy as np, pandas as pd
from math import erf, sqrt
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "neural"))
import calib as cb


def example():
    rng = np.random.default_rng(20261227); al = .1
    Phi = np.vectorize(lambda z: .5 * (1 + erf(z / sqrt(2))), otypes=[float])
    p1, px = np.array([.3, .7]), np.array([.35, .6]); p2, mu = np.array([[.15, .8], [.3, .6]]), np.array([[0., 2.], [.5, 3.]])
    m1, m2 = np.array([.95, .6]), np.array([[.5, .97], [.8, .7]])                   # wrong regressions, any values in [0, 1]
    B = (1 / p1[:, None] / p2).max()
    theta = lambda r: sum(.5 * (px[h] if x else 1 - px[h]) * (Phi(r - mu[h, x]) - Phi(-r - mu[h, x])) for h in (0, 1) for x in (0, 1))
    for n in (60, 150, 600, 3000):
        q = np.empty(6000 if n <= 600 else 1500)
        for b in range(len(q)):
            h = (rng.random(n) < .5).astype(int); t1 = rng.random(n) < p1[h]; x = (rng.random(n) < px[h]).astype(int); t2 = rng.random(n) < p2[h, x]
            r = np.abs(mu[h, x] + rng.standard_normal(n)); a1 = t1 / p1[h]; a2 = (t1 & t2) / p1[h] / p2[h, x]
            need = (1 - al) * (n + 1) + (B - 1) - (m1[h] + a1 * (m2[h, x] - m1[h]) - a2 * m2[h, x]).sum()
            o = np.argsort(r); k = np.searchsorted(np.cumsum(a2[o]), need - 1e-12); q[b] = r[o][k] if k < n else np.inf
        f = np.isfinite(q); c = np.ones(len(q)); c[f] = theta(q[f])
        print(f"example, n = {n}: coverage {c.mean():.4f} (s.e. {c.std() / sqrt(len(c)):.4f}), whole line {1 - f.mean():.3f}")


SETS = {"E1_A_radio1": "100 5000 10 15 0 15 radio1 5 6.5 1 2701 0.01 0 10000", "E1_B_none": "100 10000 20 1 1 15 none 5 0.03 1 2702 0.03 1 10000"}
rng = np.random.default_rng(7); M = 200; LVC = np.log(cb.VMAX)


def second(work, name, rep, Ks=(1, 3)):
    exe = f"{work}/m9"; a = SETS[name].split(); env = dict(os.environ, REP_START=str(rep), REP_END=str(rep + 1))
    subprocess.run([exe] + a, env=dict(env, MU_MODE="dumpfull", MU_DIR=work), capture_output=True, check=True)
    subprocess.run([exe] + a, env=dict(env, SKIP_ICE="1", SKIP_BA="1", RSCP_OUT=f"{work}/c.csv"), capture_output=True, check=True)
    C = pd.read_csv(f"{work}/c.csv"); C = C[(C.model == "sim") & (C.weights == "est")].set_index(["K", "method"])
    fn = f"{work}/full_r{rep:03d}.bin"; U, h = cb.read_full(fn); os.remove(fn)
    tgt = cb.target_actions(h["target"], h["KM"]); T0, KM, n = h["T0"], h["KM"], h["n"]
    for u in U.values():
        A = u["A"]; Cd = np.zeros((len(A), T0 + KM)); c = np.zeros(len(A))
        for t in range(T0 + KM):
            c = .5 * c + 5 * (A[:, t] & 1); Cd[:, t] = c
        u["Cp"] = Cd[:, T0 - 1:T0 - 1 + KM]; u["Rp"] = 2. * (A[:, T0 - 1:T0 - 1 + KM] >> 1); u["s"] = u["d"][:, 0] + .1; u["dp0"] = cb.diam(u["V"][:, T0 - 1])
        u["lv"] = np.log(np.maximum(u["V"][:, T0:], 1e-300)); u["lvp"] = np.log(np.maximum(u["V"][:, T0 - 1:-1], 1e-300))
    tr, nu, ca, te = (U[k] for k in ("train", "nuis", "cal", "test"))
    for K in Ks:
        fm = lambda u: np.stack([np.ones(len(u["s"])), u["d"][:, 0], u["d"][:, 0] ** 2, u["d"][:, 0] - u["dp0"], u["Cp"][:, 0], u["type"] == 2, u["type"] == 3, u["m"][:, 0]], 1).astype(float)
        f = cb.follow(tr, tgt, K)[0][:, K - 1]; b = np.linalg.lstsq(fm(tr)[f], tr["d"][f, K], rcond=None)[0]
        for u in U.values():
            u["mu"] = fm(u) @ b

        def ft(lv, gp, Cp, Rp, k, ty):                                           # one-day transition model
            Ct = .5 * Cp + 5 * (tgt[k] & 1); dt = 2. * ((tgt[k] >> 1) & 1); o = np.ones_like(lv)
            return np.stack([o, lv, gp, Cp, Rp, Ct, dt * o, ty == 2, ty == 3, dt * (ty == 1)], -1).astype(float), Ct, dt
        FF, YY = [], []; ab = np.minimum(nu["absf"], K + 1); act = nu["A"][:, T0:]
        for k in range(K):
            s = (k + 1 < ab) & (act[:, k] == tgt[k])
            FF.append(ft(nu["lv"][s, k], nu["lv"][s, k] - nu["lvp"][s, k], nu["Cp"][s, k], nu["Rp"][s, k], k, nu["type"][s])[0]); YY.append(nu["lv"][s, k + 1] - nu["lv"][s, k])
        X, y = np.concatenate(FF), np.concatenate(YY); bt = np.linalg.solve(X.T @ X + np.diag(1e-6 * np.diag(X.T @ X) + 1e-8), X.T @ y); rs = y - X @ bt
        Rn, Rc = (np.abs(u["d"][:, K] - u["mu"]) / u["s"] for u in (nu, ca))
        rg = cb.make_grid(Rn[cb.follow(nu, tgt, K)[0][:, K - 1]]); Bp = cb.fit_policy(nu, K)

        def Q(u, k, ix):
            rp = lambda v: np.repeat(v[:, None], M, 1)
            ty, lv, Cp, Rp = rp(u["type"][ix]), rp(u["lv"][ix, k]), rp(u["Cp"][ix, k]), rp(u["Rp"][ix, k]); gp = lv - rp(u["lvp"][ix, k]); dead = np.zeros_like(lv, bool)
            for j in range(k, K):
                X_, Ct, dt = ft(lv, gp, Cp, Rp, j, ty); g = X_ @ bt + rs[rng.integers(len(rs), size=lv.shape)]
                nl = np.where(dead, lv, lv + g); gp, Cp, Rp = g, Ct, np.full_like(lv, dt); dead |= nl >= LVC; lv = np.minimum(nl, LVC)
            sc = np.sort(np.abs(cb.diam(np.exp(lv)) - rp(u["mu"][ix])) / rp(u["s"][ix]), 1)
            return np.stack([np.searchsorted(r, rg, side="right") for r in sc]) / M

        def parts(u):
            Wt, _, ak = cb.cum_weights(u, Bp, tgt, K); q = []
            for k in range(K):
                ix = np.where((k < ak) & ((k == 0) | (Wt[:, k - 1] > 0)))[0]; z = np.zeros((n, cb.G)); z[ix] = Q(u, k, ix); q.append(z)
            return Wt, ak, q
        Wtr, atr, qtr = parts(tr); Wca, aca, qca = parts(ca); mx = max(Wtr.max(), Wca.max(), cb.cum_weights(nu, Bp, tgt, K)[0].max())
        w = np.sort(Wca[cb.follow(ca, tgt, K)[0][:, K - 1], K - 1]); L99 = w[int(np.floor(.99 * (len(w) - 1)))]
        Rcf = np.abs(te["dcf"][:, K - 1] - te["mu"]) / te["s"]
        for nm, L, B in (("rscp", np.inf, mx), ("rscp_trunc", L99, L99)):
            g = qtr[0].mean(0)
            for k in range(K - 1):
                g = g + (np.minimum(Wtr[:, k], L) * ((Wtr[:, k] > 0) & (k + 1 < atr))) @ (qtr[k + 1] - qtr[k]) / n
            j = np.argmax(g >= .9); s0 = rg[j - 1] + (.9 - g[j - 1]) / (g[j] - g[j - 1]) * (rg[j] - rg[j - 1])
            m = [np.array([np.interp(s0, rg, r) for r in z]) for z in qca]; phi = m[0].copy(); wl = np.zeros(n)
            for k in range(K):
                on = (Wca[:, k] > 0) & (k < aca); last = on & ((k == K - 1) | (k + 1 >= aca)); a_k = np.minimum(Wca[:, k], L)
                if k + 1 < K:
                    phi += np.where(on & ~last, a_k * (m[k + 1] - m[k]), 0)
                phi -= np.where(last, a_k * m[k], 0); wl += np.where(last, a_k, 0)
            o = np.argsort(Rc); i = np.searchsorted(np.cumsum(wl[o]), .9 * (n + 1) + B - 1 - phi.sum()); q = Rc[o][i] if i < n else np.inf
            c = C.loc[(K, nm)]
            print(f"{name} rep {rep} K={K} {nm:10s} s0 {s0:.4f} / {c.s0:.4f}   threshold {q:.4f} / {c.q:.4f}   coverage {(Rcf <= q).mean():.4f} / {c.coverage:.4f}   (Python / C)")


if __name__ == "__main__":
    work = os.path.abspath(sys.argv[1]); os.makedirs(work, exist_ok=True)
    subprocess.run(["gcc", "-O2", "-ffp-contract=off", "-w", "-o", f"{work}/m9", f"{H}/seqconf_main_v9.c", "-lm"], check=True)
    example()
    for a in (("E1_A_radio1", 0), ("E1_A_radio1", 1), ("E1_B_none", 0)):
        second(work, *a)
