"""
Exact enumeration check of Lemma 1 (law of the selected trajectories) and Proposition 1(i)
for a random discrete model with a STOCHASTIC target policy, K = 3, binary actions.
  Lemma 1:  p_M(z) = p_e(z) / (C(z) P(M)),  P(M) = E_e[1/C]
  Prop 1(i): E_M[f(Y) | X1] = E_e[f(Y) g | X1] / E_e[g | X1],  g = prod_{k>=2} 1/c_k
"""
import random, itertools
def check(seed, K=3, nx=3):
    rnd = random.Random(seed)
    def rd(n):
        w = [rnd.random() + 0.05 for _ in range(n)]; s = sum(w); return [v / s for v in w]
    px1 = rd(nx); tr = {}; pb = {}; pe = {}
    def hists(k):
        if k == 1:
            for x in range(nx): yield (x,)
        else:
            for h in hists(k - 1):
                for t in (0, 1):
                    for x in range(nx): yield h + (t, x)
    for k in range(1, K + 1):
        for h in hists(k):
            pb[h] = 0.05 + 0.9 * rnd.random(); pe[h] = rnd.random()
            for t in (0, 1): tr[(h, t)] = rd(nx)
    P = lambda d, h, t: d[h] if t == 1 else 1 - d[h]
    c = lambda h: P(pe, h, 1) / P(pb, h, 1) + P(pe, h, 0) / P(pb, h, 0)
    pa = lambda h, t: P(pe, h, t) / (P(pb, h, t) * c(h))
    # enumerate trajectories z = (x1,t1,x2,...,tK,y)
    trajs = []
    def rec(h, k, pbz, pez, pmz, C):
        if k == K + 1:
            trajs.append((h, pbz, pez, pmz, C)); return
        for t in (0, 1):
            for xn in range(nx):
                q = tr[(h, t)][xn]
                rec(h + (t, xn), k + 1, pbz * P(pb, h, t) * q, pez * P(pe, h, t) * q, pmz * P(pb, h, t) * pa(h, t) * q, C * c(h))
    for x1 in range(nx): rec((x1,), 1, px1[x1], px1[x1], px1[x1], 1.0)
    PM = sum(t[3] for t in trajs)                                   # P(M) = sum_z p_b(z) P(M|z)
    PM2 = sum(t[2] / t[4] for t in trajs)                           # E_e[1/C]
    err_lemma = max(abs(t[3] / PM - t[2] / (t[4] * PM)) for t in trajs) + abs(PM - PM2)
    # Prop 1(i) with f(y) = y and g = prod_{k>=2} 1/c_k = c_1(x1) / C
    err_prop = 0.0
    for x1 in range(nx):
        sel = [t for t in trajs if t[0][0] == x1]
        lhs = sum(t[3] * t[0][-1] for t in sel) / sum(t[3] for t in sel)
        g = lambda t: c((x1,)) / t[4]
        rhs = sum(t[2] * t[0][-1] * g(t) for t in sel) / sum(t[2] * g(t) for t in sel)
        err_prop = max(err_prop, abs(lhs - rhs))
    return err_lemma, err_prop
w1 = w2 = 0
for s in range(300):
    a, b = check(s); w1 = max(w1, a); w2 = max(w2, b)
print("Lemma 1 max error: %.2e   Proposition 1(i) max error: %.2e   (300 random models, K = 3)" % (w1, w2))
