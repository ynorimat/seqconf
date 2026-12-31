"""check_additions_20261231.py -- Monte Carlo checks of Examples 1 and 2 (31 December 2026).

1. Example 1: Algorithm 2 of Zhang, Shi and Luo (2023) for a deterministic target with the true propensities and the true selection probability, which is
   constant (the weights cancel). Conformalised quantile score with the empirical quantiles of the selected training outcomes, and |y - m| with their median.
   The coverage of a new patient under the plan is computed exactly for every calibrated interval and compared with rho (1 - alpha) / lambda.
2. Example 2: Algorithm 1 and the implementation (unrounded level, sorting, interpolation) with the 0.99 quantile of the weights, and Algorithm 1 with
   L = sqrt(n), correct propensities, both regressions equal to the empirical distribution function of the nuisance followers' scores."""
import numpy as np
A = .1


def draw(n, rho, p1, p0, D, rng):
    T1 = rng.random(n) < .5; X = rng.random(n) < rho; T2 = rng.random(n) < np.where(X, p1, p0)
    return D * (1 - X) + rng.random(n), X, T1, T2


def mass(lo, hi, rho, D):                                        # probability of [lo, hi] under the plan
    f = lambda c: max(0.0, min(hi, c + 1) - max(lo, c)); return rho * f(0) + (1 - rho) * f(D)


def example1(rng, rho=.1, p1=.95, p0=.002, D=3):
    lam = rho * p1 / (rho * p1 + (1 - rho) * p0); print(f"1. lambda {lam:.4f}, limit {rho * (1 - A) / lam:.4f}")
    for n, reps in ((20000, 200), (200000, 200)):
        c = np.zeros((reps, 2))
        for i in range(reps):
            y, _, a, b = draw(n, rho, p1, p0, D, rng); ytr = y[a & b]; y, _, a, b = draw(n, rho, p1, p0, D, rng); yc = y[a & b]
            k = int(np.ceil((1 - A) * (len(yc) + 1))) - 1
            lo, hi = np.quantile(ytr, [A / 2, 1 - A / 2]); q = np.sort(np.maximum(lo - yc, yc - hi))[k]; c[i, 0] = mass(lo - q, hi + q, rho, D)
            m = np.median(ytr); q = np.sort(np.abs(yc - m))[k]; c[i, 1] = mass(m - q, m + q, rho, D)
        print(f"   n = {n}: mean coverage {c[:, 0].mean():.4f} (quantile score), {c[:, 1].mean():.4f} (|y - m|)")


def example2(rng, rho=.1, p1=.95, p0=.0005, D=3, GQ=28, G=48):
    lam = rho * p1 / (rho * p1 + (1 - rho) * p0); u = 1 - .6 * (.002 / .6) ** (np.arange(GQ) / (GQ - 1)); us = u[np.argmax(u >= 1 - A)]
    print(f"2. lambda {lam:.6f}, u* {us:.4f}, limits {rho * us / lam:.4f} (Algorithm 1), {rho * (1 - A) / lam:.4f} (implementation); bound of Corollary 1(b) {(1 - rho) * (1 - p0 / p1):.3f}")
    for n, reps in ((10000, 4000), (100000, 400), (1000000, 100), (4000000, 40)):
        cov = np.zeros((reps, 3)); lev = np.zeros(reps)
        for i in range(reps):
            y, _, a, b = draw(n, rho, p1, p0, D, rng); rn = np.sort(y[a & b]); y, X, a, b = draw(n, rho, p1, p0, D, rng); f = a & b; rc, w = y[f], 2 / np.where(X[f], p1, p0)
            rg = np.empty(G); rg[:GQ] = rn[(u * (len(rn) - 1)).astype(int)]; top = 3 * rn[-1]; rg[GQ:] = rg[GQ - 1] * (top / rg[GQ - 1]) ** (np.arange(1, G - GQ + 1) / (G - GQ))
            m = np.searchsorted(rn, rg, side="right") / len(rn); ind = rc[:, None] <= rg       # m_1 = m_2 = m: the first increment is zero
            th = lambda L: m + (np.minimum(w, L)[:, None] * (ind - m)).sum(0) / n
            L = np.quantile(w, .99); Lg = 2 ** (np.floor(4 * np.log2(L) + 1e-9) / 4); lev[i] = L
            def stated(t):
                ok = np.maximum.accumulate(t) >= 1 - A; return rg[np.argmax(ok)] if ok.any() else np.inf
            t = np.sort(th(L)); j = int(np.argmax(t >= 1 - A)); qi = np.inf if t[j] < 1 - A else rg[0] if j == 0 else rg[j - 1] + (1 - A - t[j - 1]) / (t[j] - t[j - 1]) * (rg[j] - rg[j - 1])
            for h, q in enumerate((stated(th(Lg)), qi, stated(th(np.sqrt(n))))): cov[i, h] = mass(0, min(q, 99), rho, D)
        print(f"   n = {n}: median coverage {np.round(np.median(cov, 0), 3).tolist()}, mean {np.round(cov.mean(0), 3).tolist()} (Algorithm 1, implementation, L = sqrt n); share of repetitions with the level 2/{p1}: {(lev < 3).mean():.2f}")


if __name__ == "__main__":
    r = np.random.default_rng(20261231); example1(r); example2(r)
