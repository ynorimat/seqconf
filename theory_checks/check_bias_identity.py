"""
Exact check (enumeration, no sampling) of the bias identity for the truncated doubly robust CDF estimator:

  psi_L(r) - theta(r) = sum_k E_e[ (1 - min(Pi_k, L / W_k)) * eps_k(r, H_k) ],

  psi_L = E_b[ mh_1 + sum_k min(What_k, L) (mh_{k+1} - mh_k) ],  mh_{K+1} = 1{R <= r},
  Pi_k = prod_{j<=k} pi_j / pihat_j,  W_k = prod_{j<=k} 1 / pi_j  (on the target path),
  eps_k = mh_k - E_b[ mh_{k+1} | H_k, T_k = a_k ].
Arbitrary discrete DGP, arbitrary nuisances (pihat, mh), arbitrary truncation level L.
"""
import itertools, random

def run(seed, K=3, nx=3, L=None):
    rnd = random.Random(seed)
    a = [rnd.randint(0, 1) for _ in range(K)]                    # target sequence
    # transition tables p(x_{k+1} | h_k, t_k), behaviour pi(1 | h_k), estimates
    tr, pb, pbh, mh = {}, {}, {}, {}
    def hist_iter(k):                                            # all histories H_k = (x1,t1,...,x_k)
        if k == 1:
            for x in range(nx): yield (x,)
        else:
            for h in hist_iter(k - 1):
                for t in (0, 1):
                    for x in range(nx): yield h + (t, x)
    def rand_dist(n):
        w = [rnd.random() + 0.05 for _ in range(n)]; s = sum(w); return [v / s for v in w]
    px1 = rand_dist(nx)
    for k in range(1, K + 1):
        for h in hist_iter(k):
            pb[h] = 0.05 + 0.9 * rnd.random()
            pbh[h] = 0.05 + 0.9 * rnd.random()
            for t in (0, 1): tr[(h, t)] = rand_dist(nx)     # x_{k+1} (x_{K+1} is Y)
    score = {}                                              # R = s(x1, y), arbitrary
    for x1 in range(nx):
        for y in range(nx): score[(x1, y)] = rnd.random()
    r = 0.5
    for k in range(1, K + 1):
        for h in hist_iter(k): mh[h] = rnd.random()         # arbitrary mh_k(r, h_k) in [0,1]
    if L is None: L = 1e300
    pi = lambda h, t: pb[h] if t == 1 else 1 - pb[h]
    pih = lambda h, t: pbh[h] if t == 1 else 1 - pbh[h]
    # enumerate full trajectories under behaviour
    psi = 0.0
    def rec(h, k, prob, What):          # h = H_k, prob = P_b(H_k), What = What_{k-1} (untruncated)
        nonlocal psi
        if k == K + 1:
            return
        for t in (0, 1):
            pt = pi(h, t)
            Wk = What * (1.0 / pih(h, t) if t == a[k - 1] else 0.0)
            for xn in range(nx):
                p = prob * pt * tr[(h, t)][xn]
                hn = h + (t, xn)
                nxt = (1.0 if score[(h[0], xn)] <= r else 0.0) if k == K else mh[hn]
                psi_add = min(Wk, L) * (nxt - mh[h])
                psi += p * psi_add
                if k < K: rec(hn, k + 1, p, Wk)
    for x1 in range(nx):
        psi += px1[x1] * mh[(x1,)]
        rec((x1,), 1, px1[x1], 1.0)
    # theta and the right-hand side under the target law
    theta, rhs = 0.0, 0.0
    def cond_next(h, k):                 # E_b[mh_{k+1} | H_k = h, T_k = a_k]
        t = a[k - 1]; s = 0.0
        for xn in range(nx):
            hn = h + (t, xn)
            nxt = (1.0 if score[(h[0], xn)] <= r else 0.0) if k == K else mh[hn]
            s += tr[(h, t)][xn] * nxt
        return s
    def rec_e(h, k, prob, Pi_prev, W_prev):
        nonlocal theta, rhs
        t = a[k - 1]
        Pi_k = Pi_prev * pi(h, t) / pih(h, t)
        W_k = W_prev / pi(h, t)
        eps = mh[h] - cond_next(h, k)
        rhs += prob * (1 - min(Pi_k, L / W_k)) * eps
        for xn in range(nx):
            p = prob * tr[(h, t)][xn]
            if k == K:
                theta += p * (1.0 if score[(h[0], xn)] <= r else 0.0)
            else:
                rec_e(h + (t, xn), k + 1, p, Pi_k, W_k)
    for x1 in range(nx):
        rec_e((x1,), 1, px1[x1], 1.0, 1.0)
    return psi - theta, rhs

worst = 0.0
for seed in range(200):
    for L in (None, 2.0, 5.0, 20.0):
        lhs, rhs = run(seed, K=3, L=L)
        worst = max(worst, abs(lhs - rhs))
print("max |(psi_L - theta) - RHS| over 200 random models x 4 truncation levels:", worst)
lhs, rhs = run(7, K=3, L=3.0); print("example: lhs = %.6f  rhs = %.6f" % (lhs, rhs))
# sanity: with correct nuisances the bias is zero
