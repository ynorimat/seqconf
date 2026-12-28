# Monte Carlo check of Example 1: split conformal on followers (unweighted) and with path weights 1/p_{x2}.
import numpy as np, sys
def run(rho, p1, p0, alpha=0.1, D=10.0, n=40000, reps=200, seed=1):
    rng = np.random.default_rng(seed)
    lam = rho*p1/(rho*p1+(1-rho)*p0); m = 1/(2*lam)
    cov_u, cov_w = [], []
    for _ in range(reps):
        t1 = rng.random(n) < 0.5
        x2 = rng.random(n) < rho                       # given T1=1
        t2 = rng.random(n) < np.where(x2, p1, p0)
        f = t1 & t2
        y = np.where(x2, rng.random(n), D + rng.random(n))[f]
        w = (2/np.where(x2, p1, p0))[f]
        s = np.abs(y - m)
        o = np.argsort(s); s, w = s[o], w[o]
        k = int(np.ceil((1-alpha)*(len(s)+1)))
        qu = s[k-1] if k <= len(s) else np.inf
        # oracle path weight for the test point: x2 drawn from target law
        cw = np.cumsum(w); tot = cw[-1]
        def qw(tw):
            j = np.searchsorted(cw, (1-alpha)*(tot+tw))
            return s[j] if j < len(s) else np.inf
        q1, q0 = qw(2/p1), qw(2/p0)                      # test weight depends on the test patient's x2
        # exact target coverage given thresholds: Y|x2=1 ~ U(0,1), Y|x2=0 ~ U(D,D+1)
        def pc(q, ones):
            lo, hi = m-q, m+q
            return max(0, min(1, hi)-max(0, lo)) if ones else max(0, min(D+1, hi)-max(D, lo))
        cov_u.append(rho*pc(qu,1) + (1-rho)*pc(qu,0))
        cov_w.append(rho*pc(q1,1) + (1-rho)*pc(q0,0))
    form = (1-alpha)*(rho+(1-rho)*p0/p1)
    print(f"rho={rho} p1={p1} p0={p0} lambda={lam:.4f}  unweighted {np.mean(cov_u):.4f} (sd {np.std(cov_u):.4f})  formula {form:.4f}  path-weighted {np.mean(cov_w):.4f}")
for args in [(0.5,0.9,0.1),(0.5,0.9,0.05),(0.2,0.95,0.02),(0.1,0.95,0.01)]:
    run(*args)
