"""calib.py -- Algorithm 1 of the paper in numpy, for an external interval model and an external outcome model.

Reads the files written by  MU_MODE=dumpfull seqconf_main_v8  (same patients as the published tumour runs) and repeats the
calibration of seqconf_main.c: logistic propensities on [1, policy statistic, diameter], truncation level = 0.99 quantile of the
calibration followers' weights, grid of 28 follower-score quantiles + 20 geometric points, sorting and interpolation.

Score: s(h1, y) = |y - c(h1)| / w(h1), where [l, u] is the model's own 90% interval, c = (l + u) / 2 and w = u - l.
The model's own interval is {s <= 1/2}; calibration returns {s <= q}, i.e. the same interval stretched by the factor 2q.
"""
import numpy as np

G, GQ, ALPHA = 48, 28, 0.1
VMAX = 4 / 3 * np.pi * (13.0 / 2) ** 3
W_MIN = 1e-3      # cm; floor of the model interval width in the score


def diam(v):
    return 2.0 * np.cbrt(np.maximum(v, 0) / (4 / 3 * np.pi))


def read_full(path):
    b = np.fromfile(path, dtype="<i4", count=8)
    assert b[0] == 0x46555153, path
    n, nt, t0, km, rep, code = (int(x) for x in b[2:8])
    p = 2 + (t0 + 1) + km + t0 + km + km + km + km + km
    x = np.fromfile(path, dtype="<f4", offset=32).reshape(-1, p)
    assert len(x) == 3 * n + nt, path
    out, i = {}, 0
    for name, m in (("train", n), ("nuis", n), ("cal", n), ("test", nt)):
        a = x[i:i + m]; i += m; j = 0
        def take(k):
            nonlocal j
            r = a[:, j:j + k]; j += k
            return r
        d = dict(type=take(1)[:, 0].astype(int), absf=take(1)[:, 0].astype(int), V=np.concatenate([take(t0 + 1), take(km)], 1).astype(np.float64),
                 A=np.concatenate([take(t0), take(km)], 1).astype(int), m=take(km).astype(np.float64), pc=take(km).astype(np.float64),
                 pr=take(km).astype(np.float64), dcf=take(km).astype(np.float64))
        d["d"] = diam(d["V"][:, t0:])                 # diameter at days T0 .. T0 + KM
        out[name] = d
    return out, dict(n=n, nt=nt, T0=t0, KM=km, rep=rep, target=code)


def target_actions(code, km):
    return {0: [0] * km, 1: [1] + [0] * (km - 1), 2: [2] + [0] * (km - 1), 3: [3] * km}[code]


def sigm(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def logit_fit(F, y, ridge=1e-2):
    """penalised Newton with step halving, as logit_fit in seqconf_main.c"""
    n, p = F.shape
    beta = np.zeros(p)
    if n < 1:
        return beta
    yb = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    beta[0] = np.log(yb / (1 - yb))
    pen = np.full(p, ridge); pen[0] = 0

    def pll(b):
        e = np.clip(F @ b, -30, 30)
        return (y * e - np.log1p(np.exp(e))).sum() - 0.5 * (pen * b * b).sum()
    cur = pll(beta)
    for _ in range(60):
        pr = sigm(F @ beta); w = np.maximum(pr * (1 - pr), 1e-9)
        H = (F * w[:, None]).T @ F + np.diag(pen); H[0, 0] += 1e-8
        dlt = np.linalg.solve(H, F.T @ (y - pr) - pen * beta)
        step, ok = 1.0, False
        for _h in range(25):
            nb = beta + step * dlt
            nl = pll(nb)
            if nl >= cur - 1e-12:
                ok = True
                break
            step *= 0.5
        if not ok:
            break
        mx = np.abs(nb - beta).max(); beta, cur = nb, nl
        if mx < 1e-7:
            break
    return beta


def follow(u, tgt, K):
    """on[i, k]: unit i is on the target path after decision k (an absorbed unit stays on it); absk: absorption stage"""
    a = u["A"][:, -len(tgt):] if u["A"].shape[1] == 0 else u["A"][:, u["A"].shape[1] - u["m"].shape[1]:]
    absk = np.minimum(u["absf"], K + 1)
    ok = (a[:, :K] == np.asarray(tgt[:K])[None]) | (np.arange(K)[None] >= absk[:, None])
    return np.cumprod(ok, 1).astype(bool), absk


def fit_policy(nu, K):
    a = nu["A"][:, nu["A"].shape[1] - nu["m"].shape[1]:]
    absk = np.minimum(nu["absf"], K + 1)
    B = []
    for k in range(K):
        s = k < absk
        F = np.stack([np.ones(s.sum()), nu["m"][s, k], nu["d"][s, k]], 1)
        B.append((logit_fit(F, (a[s, k] & 1).astype(float)), logit_fit(F, (a[s, k] >> 1).astype(float))))
    return B


def cum_weights(u, B, tgt, K, true=False):
    on, absk = follow(u, tgt, K)
    W = np.ones((len(on), K)); cur = np.ones(len(on))
    for k in range(K):
        act = k < absk
        if true:
            pc, pr = u["pc"][:, k], u["pr"][:, k]
        else:
            F = np.stack([np.ones(len(on)), u["m"][:, k], u["d"][:, k]], 1)
            pc, pr = sigm(F @ B[k][0]), sigm(F @ B[k][1])
        p = (pc if tgt[k] & 1 else 1 - pc) * (pr if tgt[k] >> 1 else 1 - pr)
        cur = np.where(act, cur / np.maximum(p, 1e-6), cur) * on[:, k]
        W[:, k] = cur
    return W, on, absk


def make_grid(r):
    r = np.sort(r); c = len(r)
    lev = 1 - 0.6 * (0.002 / 0.6) ** (np.arange(GQ) / (GQ - 1))
    g = list(r[(lev * (c - 1)).astype(int)])
    base = max(g[-1], 1e-9); top = max(3 * r[-1], 3 * base)
    g += [base * np.exp(np.log(top / base) * j / (G - GQ)) for j in range(1, G - GQ + 1)]
    g = np.array(g)
    for j in range(1, G):
        if g[j] <= g[j - 1]:
            g[j] = g[j - 1] * (1 + 1e-9) + 1e-12
    return g


def cross(rg, th, level=1 - ALPHA):
    th = np.sort(th)
    if th[0] >= level:
        return rg[0], 1
    j = np.searchsorted(th, level)          # first th[j] >= level
    if j >= len(th):
        return np.inf, 2
    t = (level - th[j - 1]) / (th[j] - th[j - 1] + 1e-15)
    return rg[j - 1] + t * (rg[j] - rg[j - 1]), 0


def weighted_q(r, w, level=1 - ALPHA):
    o = np.argsort(r); cw = np.cumsum(w[o])
    return r[o][min(np.searchsorted(cw, level * cw[-1]), len(r) - 1)]


def calibrate(units, tgt, K, c, w, simY):
    """c, w: dicts split -> centre and width of the model interval at horizon K (cm); simY(k) -> (idx, samples [len(idx), M]) :
    simulated outcomes (cm) of the calibration units idx started from H_{k+1} (k = 0: all units) under the target.
    Returns thresholds and diagnostics."""
    nu, ca = units["nuis"], units["cal"]
    w = {s: np.maximum(w[s], W_MIN) for s in w}
    Rnu = np.abs(nu["d"][:, K] - c["nuis"]) / w["nuis"]
    Rca = np.abs(ca["d"][:, K] - c["cal"]) / w["cal"]
    on_nu, _ = follow(nu, tgt, K)
    B = fit_policy(nu, K)
    W, on, absk = cum_weights(ca, B, tgt, K)
    Wt, _, _ = cum_weights(ca, None, tgt, K, true=True)
    f = on[:, K - 1]
    out = dict(followers=int(f.sum()))
    if on_nu[:, K - 1].sum() < 50 or f.sum() < 30:
        return None
    rg = make_grid(Rnu[on_nu[:, K - 1]])
    wf = np.sort(W[f, K - 1]); L = wf[int(np.floor(0.99 * (len(wf) - 1)))]
    n = len(Rca)
    # Q[k][i, j] = P(R <= rg[j] | H_{k+1}) by simulation from the outcome model
    ind = (Rca[:, None] <= rg[None]).astype(np.float64)
    Q = []
    for k in range(K):
        idx, S = simY(k)
        s = np.abs(S - c["cal"][idx][:, None]) / w["cal"][idx][:, None]
        q = np.full((n, G), np.nan)
        s.sort(axis=1)
        q[idx] = np.stack([np.searchsorted(s[i], rg, side="right") for i in range(len(idx))]) / s.shape[1]
        Q.append(q)
    phi0 = Q[0].copy(); phiL = Q[0].copy(); mk = Q[0].copy()
    for k in range(K):
        act = (W[:, k] > 0) & (k < absk)
        last = (k == K - 1) | (k + 1 >= absk)
        nx = np.where(last[:, None], ind, Q[k + 1] if k + 1 < K else ind)
        inc = np.where(act[:, None], nx - mk, 0.0)
        phi0 += W[:, k][:, None] * inc
        phiL += np.minimum(W[:, k], L)[:, None] * inc
        mk = np.where(act[:, None], nx, mk)
    q = {}
    q["gcomp"], out["flag_gcomp"] = cross(rg, Q[0].mean(0))
    q["dr"], out["flag_dr"] = cross(rg, phi0.mean(0))
    q["dr_trunc"], out["flag_dr_trunc"] = cross(rg, phiL.mean(0))
    q["ipw"] = weighted_q(Rca[f], W[f, K - 1])
    q["split"] = np.sort(Rca[f])[min(int(np.ceil(0.9 * (f.sum() + 1))) - 1, f.sum() - 1)]
    out.update(L=float(L), ess_true=float(Wt[f, K - 1].sum() ** 2 / (Wt[f, K - 1] ** 2).sum()), q=q)
    return out


def evaluate(units, K, c, w, q):
    """coverage, mean width and mean interval (Winkler) score on the test units' counterfactual outcomes; q = 1/2 is the model itself.
    The intervals are not clipped to the range of the outcome."""
    y = units["test"]["dcf"][:, K - 1]; w = np.maximum(w, W_MIN)
    if not np.isfinite(q):
        return 1.0, np.nan, np.nan
    lo, hi = c - q * w, c + q * w
    sc = hi - lo + 2 / ALPHA * np.maximum(lo - y, 0) + 2 / ALPHA * np.maximum(y - hi, 0)
    return float(np.mean((y >= lo) & (y <= hi))), float(np.mean(hi - lo)), float(np.mean(sc))
