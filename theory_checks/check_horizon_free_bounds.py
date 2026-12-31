"""check_horizon_free_bounds.py -- numerical checks of Corollary 1(b), of Lemma A.5 and of the last statement of Theorem 2.

1. Exact enumeration on 3,000 random discrete models (K <= 5, correct propensities, arbitrary outcome regressions), six levels L each:
   |beta_L| <= E_a[(1 - L/W_K)^+];  for L >= 1: E[(phi_L - 1/2)^2] <= E_a[min(W_K, L)] - 3/4, hence the same bound for Var(phi_L), and the
   identity of the proof, E[(phi_L - 1/2)^2] = E_a[A_0 + sum_k c_k (A_k - A_{k-1})].
2. The one-stage law of Lemma A.5 that attains the bound, for several L (exact enumeration).
3. 60 random models with wrong propensities and wrong regressions, 400 calibration samples each: how often the coverage of the threshold
   of Algorithm 1 is below 1 - alpha - max beta_L - b_n(log(|G|/eta)), eta = 0.1."""
import itertools
import numpy as np


def model(K, X, rng, small=False):
    P = {}
    def tr(h):                                                    # transition law of the next covariate (last one: the outcome)
        if h not in P: P[h] = rng.dirichlet(np.ones(X) * .7)
        return P[h]
    hist = lambda k: itertools.product(range(X), repeat=k)
    pi = {h: 1.0 if rng.random() < .1 else (10 ** rng.uniform(-3, 0) if small else rng.uniform(.03, 1)) for k in range(1, K + 1) for h in hist(k)}
    m = {h: rng.random() if rng.random() < .5 else float(rng.integers(2)) for k in range(1, K + 1) for h in hist(k)}
    m.update({h: float(rng.integers(2)) for h in hist(K + 1)})   # the indicator 1{s <= r}
    return list(hist(K + 1)), tr, pi, m


def part1(rng):
    bad, tight, n, e = np.zeros(4, int), np.zeros(3), 0, 1e-9
    for t in range(3000):
        K = int(rng.integers(1, 6)); X = 2 if K > 3 else 3
        paths, tr, pi, m = model(K, X, rng, small=t % 2 == 0)
        pa = np.array([np.prod([tr(z[:k])[z[k]] for k in range(K + 1)]) for z in paths])
        p = np.array([[1.0] + [pi[z[:k]] for k in range(1, K + 1)] for z in paths]); W = 1 / np.cumprod(p, 1)
        M = np.array([[0.0] + [m[z[:k]] for k in range(1, K + 2)] for z in paths])
        for L in (0.5, 1.0, 2.0, 5.0, 20.0, 200.0):
            v = np.minimum(W, L); v[:, 0] = 1
            E1 = E2 = 0.0
            for J in range(K + 1):                                # J: stages followed before the first departure
                pr = pa / W[:, J] * ((1 - p[:, J + 1]) if J < K else 1)
                phi = M[:, 1] + sum(v[:, k] * (M[:, k + 1] - M[:, k]) for k in range(1, J + 1))
                E1 += (pr * phi).sum(); E2 += (pr * phi ** 2).sum()
            beta = E1 - (pa * M[:, K + 1]).sum(); bA = (pa * np.clip(1 - L / W[:, K], 0, None)).sum()
            n += 1; bad[0] += abs(beta) > bA + e
            if bA > 1e-6: tight[0] = max(tight[0], abs(beta) / bA)
            if L >= 1:
                b = (pa * np.minimum(W[:, K], L)).sum() - .75; var, sec = E2 - E1 ** 2, E2 - E1 + .25
                x = M - .5; d = np.diff(v, axis=1)                # x[:, j] = m_j - 1/2, d[:, j - 1] = v_j - v_{j-1}
                A = [x[:, 1] ** 2] + [x[:, k + 1] ** 2 + sum(d[:, j - 1] * (x[:, k + 1] - x[:, j]) ** 2 for j in range(1, k + 1)) for k in range(1, K + 1)]
                rhs = (pa * (A[0] + sum(v[:, k] / W[:, k] * (A[k] - A[k - 1]) for k in range(1, K + 1)))).sum()
                bad[1:] += [sec > b * (1 + e) + e, var > b * (1 + e) + e, abs(sec - rhs) > 1e-7 * max(1, sec)]
                tight[1:] = np.maximum(tight[1:], [sec / b, var / b])
    print(f"1. {n} cases; violations (bias, second moment, variance, identity): {bad.tolist()}; largest ratio to the bound (bias, second moment, variance): {np.round(tight, 3).tolist()}")


def part2():
    gap = 0.0
    for L in (1.0, 1.5, 2.0, 7.0, 100.0, 1e4):                    # B fair bit = indicator of {s <= r}; T = a with probability 1/L; m_1 = 1 - B
        pr = np.array([.5 / L, .5 * (1 - 1 / L), .5 / L, .5 * (1 - 1 / L)]); phi = np.array([L, 0, 1 - L, 1.0])
        gap = max(gap, abs((pr * phi ** 2).sum() - (pr * phi).sum() ** 2 - (L - .75)) / L)
    print(f"2. largest relative difference between the variance and L - 3/4 for the extremal law: {gap:.1e}")


def part3(rng):
    worst, alpha, eta = 0.0, .1, .1
    for t in range(60):
        K, X, nG, n, L = int(rng.integers(1, 4)), 3, 8, int(rng.integers(50, 400)), float(rng.choice([2, 5, 20]))
        paths, tr, pi, _ = model(K, X, rng)
        sc = rng.integers(0, nG, size=len(paths))                 # score of each path: 0, ..., nG - 1
        ph = {h: float(np.clip(pi[h] * rng.uniform(.5, 1.5), .03, 1)) for h in pi}
        mh = [{h: rng.random() for h in pi} for r in range(nG)]
        pa = np.array([np.prod([tr(z[:k])[z[k]] for k in range(K + 1)]) for z in paths])
        p1, p2 = (np.array([[q[z[:k]] for k in range(1, K + 1)] for z in paths]) for q in (pi, ph)); v = np.minimum(1 / np.cumprod(p2, 1), L)
        phi, pr = np.zeros((nG, len(paths), K + 1)), np.zeros((len(paths), K + 1))
        for J in range(K + 1):
            pr[:, J] = pa * p1[:, :J].prod(1) * ((1 - p1[:, J]) if J < K else 1)
            for r in range(nG):
                M = np.array([[mh[r][z[:k]] for k in range(1, K + 1)] + [float(sc[i] <= r)] for i, z in enumerate(paths)])
                phi[r, :, J] = M[:, 0] + sum(v[:, k - 1] * (M[:, k] - M[:, k - 1]) for k in range(1, J + 1))
        theta = np.array([(pa * (sc <= r)).sum() for r in range(nG)]); pf = pr.ravel() / pr.sum(); Phi = phi.reshape(nG, -1)
        mu = (Phi * pf).sum(1); sd = np.sqrt(((Phi ** 2) * pf).sum(1) - mu ** 2).max(); beta = max(0, (mu - theta).max())
        c, u = max(1, 2 * L - 1), np.log((nG + 1) / eta)          # the grid includes +infinity
        bound = 1 - alpha - beta - min(c * np.sqrt(u / 2 / n), sd * np.sqrt(2 * u / n) + c * u / 3 / n)
        cov = []
        for est in rng.multinomial(n, pf, size=400) @ Phi.T / n:
            ok = np.where(np.maximum.accumulate(est) >= 1 - alpha)[0]; cov.append(theta[ok[0]] if len(ok) else 1.0)
        worst = max(worst, float((np.array(cov) < bound - 1e-12).mean()))
    print(f"3. largest share of calibration samples below the bound: {worst:.3f} (allowed: {eta})")


if __name__ == "__main__":
    r = np.random.default_rng(20261228)
    part1(r); part2(); part3(r)
