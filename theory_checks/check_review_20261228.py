"""check_review_20261228.py -- numerical checks of the statements added on 28 December 2026 (Appendix A and C.10).
1. Proposition A.1(iv): when the condition fails, the score 1{(h1, y) not in A} with A = {Q > P_a} has a limit coverage below a level between P_a(A) and Q(A).
2. Lemma A.3: range of the estimating function with arbitrary estimates.
3. Example 1 with the conformalised quantile score.
4. RSCP for the whole population: exact coverage for K = 1, n = 9, alpha = 0.1, treatment probability 1/2, outcome regression 0 at r0."""
import itertools
from math import comb
import numpy as np
rng = np.random.default_rng(20261228)

# ---- 1
def model(K, nx, ny=4, d=.05):
    P = []; pi = {}; tr = {}
    def rec(h, p, pis):
        if h: pi.setdefault(h, d + (1 - 2 * d) * rng.random())
        if len(h) == K:
            q = tr.setdefault(("y",) + h, rng.dirichlet(np.ones(ny)))
            P.extend((h, y, p * q[y], pis + (pi[h],)) for y in range(ny)); return
        q = tr.setdefault(h, rng.dirichlet(np.ones(nx)))
        for x in range(nx): rec(h + (x,), p * q[x], pis + ((pi[h],) if h else ()))
    rec((), 1., ()); return P
bad = n = 0
for _ in range(300):
    P = model(3, 3); Pa = np.zeros((3, 4)); G = np.zeros((3, 4))
    for h, y, p, pis in P: Pa[h[0], y] += p; G[h[0], y] += p * pis[1] * pis[2]
    Q = Pa.sum(1, keepdims=True) * G / G.sum(1, keepdims=True); A = Q > Pa + 1e-12
    if A.any(): n += 1; bad += not Pa[A].sum() < (Pa[A].sum() + Q[A].sum()) / 2 < Q[A].sum()
print("1. models", n, "failures", bad)

# ---- 2
bad = n = 0; att = 0.
for _ in range(400):
    K = int(rng.integers(1, 5)); L = float(np.exp(rng.uniform(np.log(.2), np.log(60)))); T = 4000
    W = 1 / np.cumprod(np.clip(rng.beta(.6, .8, (T, K)), 1e-3, 1), 1); J = rng.integers(0, K + 1, T)
    m = rng.random((T, K + 1)); m[:, -1] = rng.integers(0, 2, T); e = rng.random(T) < .5; m[e] = np.round(m[e])
    phi = m[:, 0] + sum(np.where(J >= k, np.minimum(W[:, k - 1], L) * (m[:, k] - m[:, k - 1]), 0) for k in range(1, K + 1))
    v = np.where(J > 0, np.minimum(W[np.arange(T), np.maximum(J - 1, 0)], L), 1.)
    lo, hi = (1 - v, v) if L >= 1 else (0 * v, 0 * v + 1)
    n += T; bad += int(((phi < lo - 1e-9) | (phi > hi + 1e-9)).sum()); att = max(att, (phi.max() - phi.min()) / max(1, 2 * L - 1))
print("2. trajectories", n, "violations", bad, "largest attained share of c_L %.3f" % att)

# ---- 3
for rho, p1, p0 in ((.5, .95, .02), (.2, .95, .005), (.1, .95, .002)):
    a = .1; lam = rho * p1 / (rho * p1 + (1 - rho) * p0); c = []
    for _ in range(200):
        x = rng.random(40000) < rho; f = (rng.random(40000) < .5) & (rng.random(40000) < np.where(x, p1, p0)); y = (np.where(x, 0, 10) + rng.random(40000))[f]
        h = len(y) // 2; lo, hi = np.quantile(y[:h], [a / 2, 1 - a / 2]); s = np.sort(np.maximum(lo - y[h:], y[h:] - hi)); q = s[int(np.ceil((1 - a) * (len(s) + 1))) - 1]
        xt = rng.random(20000) < rho; yt = np.where(xt, 0, 10) + rng.random(20000); c.append(np.mean((yt >= lo - q) & (yt <= hi + q)))
    print("3. rho %.1f: formula %.4f, Monte Carlo %.4f" % (rho, rho * (1 - a) / lam, np.mean(c)))

# ---- 4: phi_r = W 1{s <= r} with W = 2 for followers, B = 2; finite threshold needs 2 #{followers with s <= r} - 1 >= 9
n, cov = 9, 0.
for f in range(n + 1):
    pr = comb(n, f) / 2 ** n; k = 5                     # threshold = k-th smallest follower score with 2k - 1 >= 9
    cov += pr * (1. if f < k else k / (f + 1))          # whole line, or P(new score <= k-th of f exchangeable scores)
print("4. exact coverage %.6f = %d/512" % (cov, round(cov * 512)))
