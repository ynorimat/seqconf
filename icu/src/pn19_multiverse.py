# multiverse (2026-12-19): adds three outcome (transition) models -- 'h1' (one hour of memory), 'r12nx' (twelve hours of
# outcome memory, no covariates) and 'gbm' (gradient-boosted trees on the twelve-hour features, residuals from 2-fold
# cross-fitting) -- next to 'tr' (three hours) and 'tr2' (twelve hours), each with gcomp_<m>, dr_<m>_trunc and
# dr_<m>_trunc_b, and 'sel5', the model with the smallest cross-validated CRPS among the five (same rule as 'sel').
# The new models use their own random streams, so every row of the original methods is unchanged.
# fix (2026-12-19): cross() returns +infinity (flag 2) when the estimate never reaches the level; nothing else changes.
# g3 (2026-12-19): adds dr_sel_trunc_b, dr_tr_trunc_b and dr_tr2_badpi_trunc_b, with the bound-aware truncation level
# (largest L in {2^(t/4)}, t=-8..48, whose Bernstein sampling term is at most 0.05; u = log(57*49/0.005)), and one
# 'ba_<name>' row per estimator (coverage column: chosen level; width column: its sampling term; frac_inf column: 1 if
# feasible), and cross() returns flag 2 when the estimate never reaches the level.
# g2 (2026-12-19): also writes an 'sd_level' row (coverage column: largest standard deviation over the finite grid of
# the truncated estimating function of dr_sel_trunc; width column: number of finite grid points).
# v*g (2026-12-19): adds *_trunc_g, the truncation level rounded down to the grid 2^(j/4), and a 'trunc_level' row per
# repetition and horizon (coverage column: level used by *_trunc; width column: rounded level). Nothing else changes.
"""
pn19_exp.py -- semi-synthetic experiment on real ICU covariates (PhysioNet/CinC Challenge 2019, CC BY 4.0).

Real part   : hourly vital signs / laboratory values and age, sex of ICU patients (cohort file from pn19_prep.py).
Synthetic   : one outcome y and two binary treatments, generated on top of the real covariates in the manner of
              the MIMIC-III semi-synthetic benchmark of Melnychuk et al. (2022, Causal Transformer):
                untreated outcome  y0_t = a_f f(X_t) + a_g g_i(t) + a_s s_{c(i)}(t) + eps_t
                                   f: random-Fourier-feature function of three covariates (fixed per DGP seed)
                                   g_i: Matern-5/2 Gaussian-process path per patient, s_c: trend of latent class c
                treatment l at t   p_l(t) = sigmoid(b_l + gamma * (wy_l * z(ybar3_t) + wx_l * h_l(X_t)))
                                   ybar3_t = mean of the observed y over hours t-2..t (time-varying confounding
                                   through the outcome), h_l: random-Fourier-feature function of three covariates
                effect             treating with l at t adds beta_l * p_l(t) / sqrt(s - t) to y_s, s = t+1..t+w_l;
                                   simultaneous treatments are combined by the minimum (as in the benchmark)
Counterfactuals: the same untreated paths with the target actions forced at hours T0..T0+K-1 (the effect scale on the
              counterfactual path uses the propensity recomputed on that path, as in the benchmark).

Unit = patient at hour T0; decisions at T0..T0+K-1; outcome Y = y at T0+K.  Each repetition draws new synthetic
randomness (GP paths, noise, treatments) and a new random split of the cohort into training / nuisance /
calibration / test patients.

Methods (names as in seqconf_main.c where they match):
  naive, baseW (weights 1/e(X_1)), ipw (Hajek, estimated path weights), wcp_oracle (true weights incl. the test
  point's true counterfactual weight), gcomp_tr / dr_tr / dr_tr_trunc (Q_k(r) from a fitted one-hour transition
  model of y simulated forward under the target, residual bootstrap), dr_tr_badpi (same with a policy model that
  ignores the outcome history), ipw_badpi, oracle (true quantile of the counterfactual score).
Policy model: gradient-boosted classifier per treatment on (ybar3, covariates) pooled over hours of the nuisance
split; badpi: logistic regression on the covariates only.

Output: one CSV row per repetition, horizon and method (same columns as seqconf_main.c RAW_OUT).
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

ALPHA = 0.1
NEW = ['h1', 'r12nx', 'gbm']          # multiverse: transition models added to 'tr' and 'tr2'
MODELS5 = ['tr', 'tr2'] + NEW
G, GQ = 48, 28


# ----------------------------------------------------------------------------------------------- DGP
class RFF:
    """random function R^d -> R from random Fourier features of an RBF kernel (standardised inputs)"""
    def __init__(self, rng, d, gamma=0.5, D=100):
        self.W = rng.normal(scale=np.sqrt(2 * gamma), size=(d, D))
        self.b = rng.uniform(0, 2 * np.pi, size=D)
        self.w = rng.normal(size=D) / np.sqrt(D)
        self.mu, self.sd = 0.0, 1.0

    def raw(self, Z):
        return np.sqrt(2.0) * np.cos(Z @ self.W + self.b) @ self.w

    def fit_scale(self, Z):
        v = self.raw(Z)
        self.mu, self.sd = v.mean(), v.std() + 1e-12

    def __call__(self, Z):
        return (self.raw(Z) - self.mu) / self.sd


class DGP:
    def __init__(self, cohort, args):
        rng = np.random.default_rng(args.dgp_seed)
        self.X, self.S, self.names = cohort['X'], cohort['S'], list(cohort['names'])
        self.N, self.L, self.P = self.X.shape
        self.T0, self.KM = args.t0, args.kmax
        assert self.L >= self.T0 + self.KM + 1
        ix = lambda nm: self.names.index(nm)
        self.f_vars = [ix(v) for v in args.f_vars.split(',')]
        self.h_vars = [[ix(v) for v in hv.split(',')] for hv in (args.h1_vars, args.h2_vars)]
        flat = self.X.reshape(-1, self.P)
        self.f = RFF(rng, len(self.f_vars)); self.f.fit_scale(flat[:, self.f_vars])
        self.h = [RFF(rng, len(v)) for v in self.h_vars]
        for h, v in zip(self.h, self.h_vars):
            h.fit_scale(flat[:, v])
        self.fX = self.f(flat[:, self.f_vars]).reshape(self.N, self.L)                 # exogenous part, fixed
        self.hX = [h(flat[:, v]).reshape(self.N, self.L) for h, v in zip(self.h, self.h_vars)]
        t = np.arange(self.L)
        d = np.abs(t[:, None] - t[None, :]) / args.gp_len
        K = (1 + np.sqrt(5) * d + 5 * d ** 2 / 3) * np.exp(-np.sqrt(5) * d)          # Matern 5/2
        self.gp_chol = np.linalg.cholesky(K + 1e-8 * np.eye(self.L))
        tau = t / (self.L - 1)
        self.trends = np.stack([-0.8 + 1.6 * tau, 0.8 - 1.6 * tau, 0.6 * np.sin(2 * np.pi * tau)])   # 3 latent classes
        self.a = args
        self.beta = np.array([args.beta1, args.beta2])
        self.bias = np.array([args.b1, args.b2])
        self.wy = np.array([args.wy1, args.wy2])
        self.wx = np.array([args.wx1, args.wx2])
        self.ysd = None   # scale of ybar3 used in the policy, fixed on the first draw

    def untreated(self, rng, idx):
        n = len(idx)
        g = rng.normal(size=(n, self.L)) @ self.gp_chol.T
        cls = rng.choice(3, size=n, p=[0.35, 0.35, 0.3])
        eps = rng.normal(scale=self.a.noise, size=(n, self.L))
        return self.a.af * self.fX[idx] + self.a.ag * g + self.a.as_ * self.trends[cls] + eps

    def propensity(self, y, t, idx):
        """p_l(t) for units idx given the (observed) outcome array y[:, :t+1]"""
        yb = y[:, max(0, t - 2):t + 1].mean(1)
        z = (yb - self.ysd[0]) / self.ysd[1]
        return np.stack([expit(self.bias[l] + self.a.gamma * (self.wy[l] * z + self.wx[l] * self.hX[l][idx, t]))
                         for l in range(2)], 1)

    def apply(self, y, t, act, p):
        """add the effects of actions act (n,2) taken at hour t to y[:, t+1:]"""
        s = np.arange(t + 1, self.L)
        dec = 1.0 / np.sqrt(s - t)
        e = np.full((len(y), len(s)), 0.0)
        for l in range(2):
            win = (s - t) <= (self.a.w1 if l == 0 else self.a.w2)
            el = np.where(act[:, l:l + 1] > 0, (self.beta[l] * p[:, l])[:, None] * dec[None, :] * win[None, :], 0.0)
            e = np.minimum(e, el)                     # min-combination of simultaneous treatments
        y[:, t + 1:] += e

    def factual(self, rng, idx, y0):
        y = y0.copy()
        if self.ysd is None:
            yb = np.stack([y[:, max(0, t - 2):t + 1].mean(1) for t in range(self.L)], 1)
            self.ysd = (yb.mean(), yb.std())
        n = len(idx)
        A = np.zeros((n, self.L, 2), np.int8); Pp = np.zeros((n, self.L, 2))
        for t in range(self.T0 + self.KM):
            p = self.propensity(y, t, idx)
            a = (rng.uniform(size=(n, 2)) < p).astype(np.int8)
            A[:, t], Pp[:, t] = a, p
            self.apply(y, t, a, p)
        return y, A, Pp

    def counterfactual(self, idx, y_fact, A_fact, target):
        """outcomes under the target actions at T0..T0+KM-1 (same untreated paths); returns y at T0+K for
        K = 1..KM and the true cumulative path weight prod 1/pi(target | H^cf) for K = 1..KM"""
        # rebuild the outcome path up to T0 from the untreated path is unnecessary: y_fact[:, :T0+1] already holds
        # the effects of actions before T0, and their future effects are re-applied below
        y = self.y0_of[idx].copy()
        for t in range(self.T0):
            p = self.propensity(y, t, idx)
            self.apply(y, t, A_fact[:, t], p)
        assert np.allclose(y[:, :self.T0 + 1], y_fact[:, :self.T0 + 1])
        W = np.ones((len(idx), self.KM)); w = np.ones(len(idx))
        for k in range(self.KM):
            t = self.T0 + k
            p = self.propensity(y, t, idx)
            act = np.tile(target[k], (len(idx), 1)).astype(np.int8)
            pr = np.prod(np.where(act > 0, p, 1 - p), 1)
            w = w / pr; W[:, k] = w
            self.apply(y, t, act, p)
        return y[:, self.T0 + 1:self.T0 + self.KM + 1], W


# ----------------------------------------------------------------------------------------------- features
def hist_feats(y, A, X, S, t, exposure):
    """features of the history at hour t (units in rows)"""
    yb = y[:, max(0, t - 2):t + 1].mean(1)
    cols = [np.ones(len(y)), y[:, t], y[:, t - 1], y[:, t - 2], yb, exposure[:, 0], exposure[:, 1]]
    return np.column_stack(cols + [X[:, t, :], S])


def exposures(A, t, L):
    """sum over past actions s < t of a_l,s / sqrt(t - s)"""
    s = np.arange(t)
    if t == 0:
        return np.zeros((A.shape[0], 2))
    return (A[:, :t, :] / np.sqrt(t - s)[None, :, None]).sum(1)


def ridge(F, y, lam=1e-3):
    H = F.T @ F; H[np.diag_indices_from(H)] += lam * (1 + np.diag(H))
    return np.linalg.solve(H, F.T @ y)


def wquant(v, w, level, extra=0.0):
    o = np.argsort(v); v, w = v[o], w[o]; c = np.cumsum(w)
    thr = level * (c[-1] + extra)
    if c[-1] < thr:
        return np.inf
    return v[np.searchsorted(c, thr)]


def cross(rg, th, level):
    th = np.sort(th)
    if th[0] >= level:
        return rg[0], 1
    j = np.argmax(th >= level)
    if th[j] < level:
        return np.inf, 2   # fix (2026-12-19): never reaches the level on the finite grid -> +infinity, as in Algorithm 1
    tt = (level - th[j - 1]) / (th[j] - th[j - 1] + 1e-15)
    return rg[j - 1] + tt * (rg[j] - rg[j - 1]), 0


# ----------------------------------------------------------------------------------------------- one repetition
def run_rep(dgp, args, rep, target, writer, meta):
    rng = np.random.default_rng([args.seed, rep])
    N, L, T0, KM = dgp.N, dgp.L, dgp.T0, dgp.KM
    perm = rng.permutation(N)
    n = args.n
    sp = {'tr': perm[:n], 'nu': perm[n:2 * n], 'ca': perm[2 * n:3 * n], 'te': perm[3 * n:3 * n + args.n_test]}
    allidx = perm[:3 * n + args.n_test]
    y0 = dgp.untreated(rng, allidx)
    dgp.y0_of = np.zeros((N, L)); dgp.y0_of[allidx] = y0
    y, A, Pp = dgp.factual(rng, allidx, y0)
    pos = {i: j for j, i in enumerate(allidx)}
    D = {}
    for s, ids in sp.items():
        j = np.array([pos[i] for i in ids])
        D[s] = dict(ids=ids, y=y[j], A=A[j], P=Pp[j], X=dgp.X[ids], S=dgp.S[ids])
    te = D['te']
    ycf, Wcf = dgp.counterfactual(te['ids'], te['y'], te['A'], target)
    tcode = (target[:, 0] + 2 * target[:, 1]).astype(int)

    # policy models (pooled over hours 2..T0+KM-1 of the nuisance split)
    nu = D['nu']
    hrs = range(2, T0 + KM)
    def pol_x(d, t, bad):
        yb = d['y'][:, max(0, t - 2):t + 1].mean(1)
        return d['X'][:, t, :] if bad else np.column_stack([yb, d['X'][:, t, :]])
    pol = []
    for bad in (False, True):
        Xp = np.vstack([pol_x(nu, t, bad) for t in hrs])
        ms = []
        for l in range(2):
            yl = np.concatenate([nu['A'][:, t, l] for t in hrs])
            m = (LogisticRegression(max_iter=500, C=1.0) if bad else
                 HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, max_leaf_nodes=15, random_state=0))
            ms.append(m.fit(Xp, yl))
        pol.append(ms)
    def pihat(d, t, k, bad):
        Xp = pol_x(d, t, bad)
        p = np.column_stack([pol[bad][l].predict_proba(Xp)[:, 1] for l in range(2)])
        a = target[k]
        return np.clip(np.prod(np.where(a > 0, p, 1 - p), 1), 1e-6, 1)

    # ---- transition models of y for Q_k(r) (parametric g-formula), fitted on the nuisance split ----
    P_ = dgp.P
    B = 12
    def sub(d, ids):
        return {k: d[k][ids] for k in ('y', 'A', 'X', 'S', 'P')}
    def ylags(buf):
        m3, m6, m12 = buf[..., -3:].mean(-1), buf[..., -6:].mean(-1), buf.mean(-1)
        return np.stack([buf[..., -1], buf[..., -2], buf[..., -3], buf[..., -4], buf[..., -6], m3, m6, m12], -1)
    def unit_const(A_, S_, t, a, Xt):
        e = exposures(A_, t, L)
        return np.column_stack([np.ones(len(a)), np.full(len(a), t / L), e, Xt, S_, a])
    def fit_basic(d):
        """3-hour memory: dy = theta . [1, y_t, y_t-1, y_t-2, ybar3, exposures, X_t, S, a, a*ybar3] + e (hours 2..)"""
        rows, dys = [], []
        for t in hrs:
            e = exposures(d['A'], t, L)
            F = hist_feats(d['y'], d['A'], d['X'], d['S'], t, e)
            a = d['A'][:, t, :].astype(float)
            rows.append(np.column_stack([F, a, a * F[:, 4:5]])); dys.append(d['y'][:, t + 1] - d['y'][:, t])
        F = np.vstack(rows); dy = np.concatenate(dys); th = ridge(F, dy)
        return ('basic', th, dy - F @ th)
    def fit_rich(d):
        """12-hour memory: lags 0,1,2,3,5, means over 3, 6, 12 hours, hour of stay (hours 11..)"""
        rows, dys = [], []
        for t in range(B - 1, T0 + KM):
            a = d['A'][:, t, :].astype(float)
            yl = ylags(d['y'][:, t - B + 1:t + 1])
            rows.append(np.column_stack([unit_const(d['A'], d['S'], t, a, d['X'][:, t, :]), yl, a * yl[:, 5:6]]))
            dys.append(d['y'][:, t + 1] - d['y'][:, t])
        F = np.vstack(rows); dy = np.concatenate(dys); th = ridge(F, dy)
        return ('rich', th, dy - F @ th)
    def const_nx(A_, t, a):
        e = exposures(A_, t, L)
        return np.column_stack([np.ones(len(a)), np.full(len(a), t / L), e, a])
    def fit_h1(d):
        """1-hour memory: dy = theta . [1, t/L, exposures, X_t, S, a, y_t, a*y_t] + e (hours 2..)"""
        rows, dys = [], []
        for t in hrs:
            a = d['A'][:, t, :].astype(float); yt = d['y'][:, t:t + 1]
            rows.append(np.column_stack([unit_const(d['A'], d['S'], t, a, d['X'][:, t, :]), yt, a * yt]))
            dys.append(d['y'][:, t + 1] - d['y'][:, t])
        F = np.vstack(rows); dy = np.concatenate(dys); th = ridge(F, dy)
        return ('h1', th, dy - F @ th)
    def fit_r12nx(d):
        """12-hour outcome memory without covariates: [1, t/L, exposures, a] + lags + a*ybar3 (hours 11..)"""
        rows, dys = [], []
        for t in range(B - 1, T0 + KM):
            a = d['A'][:, t, :].astype(float)
            yl = ylags(d['y'][:, t - B + 1:t + 1])
            rows.append(np.column_stack([const_nx(d['A'], t, a), yl, a * yl[:, 5:6]]))
            dys.append(d['y'][:, t + 1] - d['y'][:, t])
        F = np.vstack(rows); dy = np.concatenate(dys); th = ridge(F, dy)
        return ('r12nx', th, dy - F @ th)
    def gbm_rows(d):
        rows, dys = [], []
        for t in range(B - 1, T0 + KM):
            a = d['A'][:, t, :].astype(float)
            yl = ylags(d['y'][:, t - B + 1:t + 1])
            rows.append(np.column_stack([unit_const(d['A'], d['S'], t, a, d['X'][:, t, :])[:, 1:], yl]))
            dys.append(d['y'][:, t + 1] - d['y'][:, t])
        return np.vstack(rows), np.concatenate(dys)
    def gbm_new():
        # scikit-learn defaults (100 iterations, learning rate 0.1, 31 leaves), early stopping on 10% of the rows
        return HistGradientBoostingRegressor(early_stopping=True, random_state=0)
    def fit_gbm(d):
        """gradient-boosted trees on the 12-hour features (hour, exposures, X_t, S, a, lags); the residuals for the
        bootstrap come from 2-fold cross-fitting over units, so that they are not shrunk by overfitting"""
        nU = len(d['y']); hU = nU // 2
        res = []
        for fa, fb in ((np.arange(hU), np.arange(hU, nU)), (np.arange(hU, nU), np.arange(hU))):
            Fa, ya = gbm_rows({k_: v[fa] for k_, v in d.items()}); Fb, yb_ = gbm_rows({k_: v[fb] for k_, v in d.items()})
            res.append(yb_ - gbm_new().fit(Fa, ya).predict(Fb))
        F, dy = gbm_rows(d)
        return ('gbm', gbm_new().fit(F, dy), np.concatenate(res))
    def simulate(model, d, u, k, steps, M, rgen=None):
        """paths of y at hours T0+k+1 .. T0+k+steps under the target actions from H_{T0+k}; shape (len(u), M, steps).
        Covariates are held at their last observed value; residuals are resampled from the fit."""
        kind, th, res = model
        rgen = rng if rgen is None else rgen
        t0 = T0 + k
        out = np.empty((len(u), M, steps))
        Apath = d['A'][u].copy()
        if kind == 'h1':
            yy = np.repeat(d['y'][u, t0][:, None], M, 1)
        elif kind == 'basic':
            yy = np.repeat(d['y'][u, t0][:, None], M, 1)
            y1 = np.repeat(d['y'][u, t0 - 1][:, None], M, 1)
            y2 = np.repeat(d['y'][u, t0 - 2][:, None], M, 1)
            th_y = th[1:5]
        elif kind == 'rich':
            nc = 2 + 2 + P_ + 2 + 2
            th_c, th_y, th_ay = th[:nc], th[nc:nc + 8], th[nc + 8:nc + 10]
            buf = np.repeat(d['y'][u, t0 - B + 1:t0 + 1][:, None, :], M, 1)
        elif kind == 'r12nx':
            nc = 2 + 2 + 2
            th_c, th_y, th_ay = th[:nc], th[nc:nc + 8], th[nc + 8:nc + 10]
            buf = np.repeat(d['y'][u, t0 - B + 1:t0 + 1][:, None, :], M, 1)
        else:
            buf = np.repeat(d['y'][u, t0 - B + 1:t0 + 1][:, None, :], M, 1)
        for j in range(steps):
            t = t0 + j
            Apath[:, t, :] = target[k + j]
            a = np.tile(target[k + j], (len(u), 1)).astype(float)
            if kind == 'h1':
                c1 = unit_const(Apath, d['S'][u], t, a, d['X'][u, t0, :]) @ th[:-3]
                dl = (c1[:, None] + th[-3] * yy + (a @ th[-2:])[:, None] * yy
                      + res[rgen.integers(0, len(res), size=yy.shape)])
                yy = yy + dl
                out[:, :, j] = yy
            elif kind == 'basic':
                e = exposures(Apath, t, L)
                const = (th[0] + e @ th[5:7] + d['X'][u, t0, :] @ th[7:7 + P_] + d['S'][u] @ th[7 + P_:9 + P_]
                         + a @ th[9 + P_:11 + P_])
                yb = (yy + y1 + y2) / 3
                dl = (const[:, None] + th_y[0] * yy + th_y[1] * y1 + th_y[2] * y2 + th_y[3] * yb
                      + (a @ th[11 + P_:13 + P_])[:, None] * yb + res[rgen.integers(0, len(res), size=yy.shape)])
                y2, y1, yy = y1, yy, yy + dl
                out[:, :, j] = yy
            elif kind in ('rich', 'r12nx'):
                if kind == 'rich':
                    cst = unit_const(Apath, d['S'][u], t, a, d['X'][u, t0, :]) @ th_c
                else:
                    cst = const_nx(Apath, t, a) @ th_c
                yl = ylags(buf)
                dl = cst[:, None] + yl @ th_y + (a @ th_ay)[:, None] * yl[..., 5] + res[rgen.integers(0, len(res), size=buf.shape[:2])]
                buf = np.concatenate([buf[..., 1:], (buf[..., -1] + dl)[..., None]], -1)
                out[:, :, j] = buf[..., -1]
            else:   # gbm
                cu = unit_const(Apath, d['S'][u], t, a, d['X'][u, t0, :])[:, 1:]
                yl = ylags(buf)
                Fq = np.concatenate([np.broadcast_to(cu[:, None, :], (len(u), M, cu.shape[1])), yl], -1)
                dl = th.predict(Fq.reshape(-1, Fq.shape[-1])).reshape(len(u), M) + res[rgen.integers(0, len(res), size=(len(u), M))]
                buf = np.concatenate([buf[..., 1:], (buf[..., -1] + dl)[..., None]], -1)
                out[:, :, j] = buf[..., -1]
        return out
    models = {'tr': fit_basic(nu), 'tr2': fit_rich(nu)}
    # ---- model choice fixed in advance (2026-12-19): 2-fold within the nuisance split, the transition model
    # with the smaller CRPS of the simulated y_{T0+j} (j = 1..Kmax) for units that followed the target through j ----
    perm_nu = rng.permutation(len(nu['y'])); half = len(perm_nu) // 2
    crps = {}
    for name, fitter in (('tr', fit_basic), ('tr2', fit_rich)):
        tot = 0.0
        for fa, fb in ((perm_nu[:half], perm_nu[half:]), (perm_nu[half:], perm_nu[:half])):
            mdl = fitter(sub(nu, fa)); db = sub(nu, fb)
            ys = simulate(mdl, db, np.arange(len(fb)), 0, KM, args.msim)
            for j in range(KM):
                fol = np.all(np.all(db['A'][:, T0:T0 + j + 1, :] == target[None, :j + 1, :], 2), 1)
                if not fol.any():
                    continue
                sm = np.sort(ys[fol, :, j], 1); yo = db['y'][fol, T0 + j + 1]; Mm = sm.shape[1]
                e1 = np.abs(sm - yo[:, None]).mean(1)
                e2 = (2.0 / Mm ** 2) * ((2 * np.arange(Mm) - Mm + 1)[None, :] * sm).sum(1)
                tot += (e1 - 0.5 * e2).sum()
        crps[name] = tot
    sel = 'tr2' if crps['tr2'] < crps['tr'] else 'tr'
    # ---- multiverse: three more transition models, each with its own random stream; same CRPS rule over all five ----
    fitters_new = {'h1': fit_h1, 'r12nx': fit_r12nx, 'gbm': fit_gbm}
    rng_new = {nm: np.random.default_rng([args.seed, rep, 7001 + i]) for i, nm in enumerate(NEW)}
    models_new = {}
    for nm in NEW:
        fitter = fitters_new[nm]; tot = 0.0
        for fa, fb in ((perm_nu[:half], perm_nu[half:]), (perm_nu[half:], perm_nu[:half])):
            mdl = fitter(sub(nu, fa)); db = sub(nu, fb)
            ys = simulate(mdl, db, np.arange(len(fb)), 0, KM, args.msim, rng_new[nm])
            for j in range(KM):
                fol = np.all(np.all(db['A'][:, T0:T0 + j + 1, :] == target[None, :j + 1, :], 2), 1)
                if not fol.any():
                    continue
                sm = np.sort(ys[fol, :, j], 1); yo = db['y'][fol, T0 + j + 1]; Mm = sm.shape[1]
                e1 = np.abs(sm - yo[:, None]).mean(1)
                e2 = (2.0 / Mm ** 2) * ((2 * np.arange(Mm) - Mm + 1)[None, :] * sm).sum(1)
                tot += (e1 - 0.5 * e2).sum()
        crps[nm] = tot
        models_new[nm] = fitter(nu)
    sel5 = min(MODELS5, key=lambda m_: crps[m_])

    for K in range(1, KM + 1):
        follow = {s: np.all(np.all(d['A'][:, T0:T0 + K, :] == target[None, :K, :], 2), 1) for s, d in D.items()}
        Ycol = {s: d['y'][:, T0 + K] for s, d in D.items()}
        # point predictor mu(X_1): ridge on H_T0 features among training followers
        def f0(d):
            return hist_feats(d['y'], d['A'], d['X'], d['S'], T0, exposures(d['A'], T0, L))
        tr = D['tr']; ftr = follow['tr']
        if ftr.sum() < 50:
            continue
        bmu = ridge(f0(tr)[ftr], Ycol['tr'][ftr])
        mu = {s: f0(d) @ bmu for s, d in D.items()}
        R = {s: np.abs(Ycol[s] - mu[s]) for s in D}
        Rcf = np.abs(ycf[:, K - 1] - mu['te'])
        rm = np.sqrt(np.mean((ycf[:, K - 1] - mu['te']) ** 2))
        ca = D['ca']; fca = follow['ca']; mc = int(fca.sum())
        if mc < 30 or follow['nu'].sum() < 50:
            continue
        # grid of r
        rr = np.sort(R['nu'][follow['nu']])
        rg = np.empty(G)
        for j in range(GQ):
            lev = 1 - 0.6 * (0.002 / 0.6) ** (j / (GQ - 1)); rg[j] = rr[int(lev * (len(rr) - 1))]
        base = max(rg[GQ - 1], 1e-9); top = max(3 * rr[-1], 3 * base)
        rg[GQ:] = base * np.exp(np.log(top / base) * np.arange(1, G - GQ + 1) / (G - GQ))
        for j in range(1, G):
            if rg[j] <= rg[j - 1]:
                rg[j] = rg[j - 1] * (1 + 1e-9) + 1e-12
        # cumulative weights on the calibration split (0 after leaving the target)
        Wc = np.zeros((n, K)); Wb = np.zeros((n, K)); Wt = np.zeros((n, K))
        on = np.ones(n, bool); w = np.ones(n); wb = np.ones(n); wt = np.ones(n)
        for k in range(K):
            t = T0 + k
            ok = on & np.all(ca['A'][:, t, :] == target[k], 1)
            w = np.where(ok, w / pihat(ca, t, k, False), 0.0)
            wb = np.where(ok, wb / pihat(ca, t, k, True), 0.0)
            pt = np.prod(np.where(target[k] > 0, ca['P'][:, t, :], 1 - ca['P'][:, t, :]), 1)
            wt = np.where(ok, wt / pt, 0.0)
            on = ok; Wc[:, k], Wb[:, k], Wt[:, k] = w, wb, wt
        # Q_k(r) by forward simulation of each transition model from H_k (units still on the target path)
        Qm = {}
        for name, mdl in models.items():
            Qx = np.zeros((n, K, G))
            for k in range(K):
                u = np.where(Wc[:, k - 1] > 0)[0] if k > 0 else np.arange(n)
                if len(u) == 0:
                    continue
                ys = simulate(mdl, ca, u, k, K - k, args.msim)[:, :, -1]
                sc = np.abs(ys - mu['ca'][u][:, None])
                Qx[u, k, :] = (sc[:, :, None] <= rg[None, None, :]).mean(1)
            Qm[name] = Qx
        Qs, Qs2 = Qm['tr'], Qm['tr2']
        for name, mdl in models_new.items():
            Qx = np.zeros((n, K, G))
            for k in range(K):
                u = np.where(Wc[:, k - 1] > 0)[0] if k > 0 else np.arange(n)
                if len(u) == 0:
                    continue
                ys = simulate(mdl, ca, u, k, K - k, args.msim, rng_new[name])[:, :, -1]
                sc = np.abs(ys - mu['ca'][u][:, None])
                Qx[u, k, :] = (sc[:, :, None] <= rg[None, None, :]).mean(1)
            Qm[name] = Qx
        Qm['sel5'] = Qm[sel5]
        ind = (R['ca'][:, None] <= rg[None, :]).astype(float)
        def dr(Wm, trunc=None, Qs=Qs):
            tot = Qs[:, 0, :].copy(); mk = Qs[:, 0, :].copy()
            for k in range(K):
                Wk = Wm[:, k] if trunc is None else np.minimum(Wm[:, k], trunc)
                nx = ind if k == K - 1 else Qs[:, k + 1, :]
                act = Wm[:, k] > 0
                tot += np.where(act[:, None], Wk[:, None] * (nx - mk), 0.0)
                mk = np.where(act[:, None], nx, mk)
            return tot.mean(0)
        def dr_units(Wm, L, Qs):
            tot = Qs[:, 0, :].copy(); mk = Qs[:, 0, :].copy()
            for k in range(K):
                Wk = np.minimum(Wm[:, k], L)
                nx = ind if k == K - 1 else Qs[:, k + 1, :]
                act = Wm[:, k] > 0
                tot += np.where(act[:, None], Wk[:, None] * (nx - mk), 0.0)
                mk = np.where(act[:, None], nx, mk)
            return tot
        def bound_aware(Wm, Qs, eta=0.05, delta=0.005):
            lam = 2.0 ** ((np.arange(57) - 8) / 4.0); u = np.log(57 * (len(rg) + 1) / delta); best = None; first = None
            for L in lam:
                sdm = dr_units(Wm, L, Qs).std(0, ddof=1).max()
                c = sdm * np.sqrt(2 * u / n) + (1 + 2 * K * L) * u / (3 * n)
                if first is None: first = (L, c, sdm)
                if c <= eta: best = (L, c, sdm)
            fe = best is not None; L, c, sdm = best if fe else first
            return dr_units(Wm, L, Qs).mean(0), L, c, sdm, fe
        def dr_sd(Wm, trunc, Qs):
            tot = Qs[:, 0, :].copy(); mk = Qs[:, 0, :].copy()
            for k in range(K):
                Wk = np.minimum(Wm[:, k], trunc)
                nx = ind if k == K - 1 else Qs[:, k + 1, :]
                act = Wm[:, k] > 0
                tot += np.where(act[:, None], Wk[:, None] * (nx - mk), 0.0)
                mk = np.where(act[:, None], nx, mk)
            return tot.std(0, ddof=1).max()
        trunc = np.quantile(Wc[fca, K - 1], 0.99)
        trunc_g = 2.0 ** (np.floor(4 * np.log2(trunc) + 1e-9) / 4)   # largest 2^(j/4) <= trunc
        q, flag = {}, {}
        q['gcomp_tr'], flag['gcomp_tr'] = cross(rg, Qs[:, 0, :].mean(0), 1 - ALPHA)
        q['dr_tr'], flag['dr_tr'] = cross(rg, dr(Wc), 1 - ALPHA)
        q['dr_tr_trunc'], flag['dr_tr_trunc'] = cross(rg, dr(Wc, trunc), 1 - ALPHA)
        q['dr_tr_badpi'], flag['dr_tr_badpi'] = cross(rg, dr(Wb), 1 - ALPHA)
        q['dr_tr_truepi'], flag['dr_tr_truepi'] = cross(rg, dr(Wt), 1 - ALPHA)      # diagnostic: true policy
        q['gcomp_tr2'], flag['gcomp_tr2'] = cross(rg, Qs2[:, 0, :].mean(0), 1 - ALPHA)
        q['dr_tr2'], flag['dr_tr2'] = cross(rg, dr(Wc, Qs=Qs2), 1 - ALPHA)
        q['dr_tr2_trunc'], flag['dr_tr2_trunc'] = cross(rg, dr(Wc, trunc, Qs=Qs2), 1 - ALPHA)
        q['dr_tr2_trunc_g'], flag['dr_tr2_trunc_g'] = cross(rg, dr(Wc, trunc_g, Qs=Qs2), 1 - ALPHA)
        q['dr_tr2_truepi'], flag['dr_tr2_truepi'] = cross(rg, dr(Wt, Qs=Qs2), 1 - ALPHA)
        q['dr_tr2_badpi'], flag['dr_tr2_badpi'] = cross(rg, dr(Wb, Qs=Qs2), 1 - ALPHA)
        ba = {}
        Qsel = Qm[sel]
        q['gcomp_sel'], flag['gcomp_sel'] = cross(rg, Qsel[:, 0, :].mean(0), 1 - ALPHA)
        q['dr_sel'], flag['dr_sel'] = cross(rg, dr(Wc, Qs=Qsel), 1 - ALPHA)
        q['dr_sel_trunc'], flag['dr_sel_trunc'] = cross(rg, dr(Wc, trunc, Qs=Qsel), 1 - ALPHA)
        q['dr_sel_trunc_g'], flag['dr_sel_trunc_g'] = cross(rg, dr(Wc, trunc_g, Qs=Qsel), 1 - ALPHA)
        for nm_, Wm_, Q_ in [('dr_sel_trunc_b', Wc, Qsel), ('dr_tr_trunc_b', Wc, Qs), ('dr_tr2_badpi_trunc_b', Wb, Qs2)]:
            th_, L_, c_, s_, fe_ = bound_aware(Wm_, Q_)
            q[nm_], flag[nm_] = cross(rg, th_, 1 - ALPHA); ba[nm_] = (L_, c_, s_, fe_)
        for nm_ in NEW + ['sel5']:
            q['gcomp_' + nm_], flag['gcomp_' + nm_] = cross(rg, Qm[nm_][:, 0, :].mean(0), 1 - ALPHA)
            q['dr_' + nm_], flag['dr_' + nm_] = cross(rg, dr(Wc, Qs=Qm[nm_]), 1 - ALPHA)
            q['dr_' + nm_ + '_trunc'], flag['dr_' + nm_ + '_trunc'] = cross(rg, dr(Wc, trunc, Qs=Qm[nm_]), 1 - ALPHA)
        for nm_ in ['tr2'] + NEW + ['sel5']:
            th_, L_, c_, s_, fe_ = bound_aware(Wc, Qm[nm_])
            q['dr_' + nm_ + '_trunc_b'], flag['dr_' + nm_ + '_trunc_b'] = cross(rg, th_, 1 - ALPHA)
            ba['dr_' + nm_ + '_trunc_b'] = (L_, c_, s_, fe_)
        rf = R['ca'][fca]
        idx = int(np.ceil((1 - ALPHA) * (mc + 1))) - 1
        q['naive'] = np.sort(rf)[idx] if idx < mc else np.inf
        q['ipw'] = wquant(rf, Wc[fca, K - 1], 1 - ALPHA)
        q['ipw_badpi'] = wquant(rf, Wb[fca, K - 1], 1 - ALPHA)
        q['ipw_truepi'] = wquant(rf, Wt[fca, K - 1], 1 - ALPHA)                       # diagnostic: true policy
        # baseline weighting: e(X_1) = P(follow | H_T0) on the nuisance split
        lr = LogisticRegression(max_iter=500).fit(f0(nu)[:, 1:], follow['nu'])
        e_ca = np.clip(lr.predict_proba(f0(ca)[fca][:, 1:])[:, 1], 1e-6, 1)
        e_te = np.clip(lr.predict_proba(f0(te)[:, 1:])[:, 1], 1e-6, 1)
        q['oracle'] = np.quantile(Rcf, 1 - ALPHA, method='higher')
        wtf = Wt[fca, K - 1]
        o = np.argsort(rf); rfs = rf[o]
        cw_t = np.cumsum(wtf[o]); cw_b = np.cumsum((1 / e_ca)[o])
        def wq_vec(cw, extra):
            thr = (1 - ALPHA) * (cw[-1] + extra)
            j = np.searchsorted(cw, thr)
            return np.where(j < len(cw), rfs[np.minimum(j, len(cw) - 1)], np.inf)
        qte = {'wcp_oracle': wq_vec(cw_t, Wcf[:, K - 1]), 'baseW': wq_vec(cw_b, 1 / e_te)}
        sW = Wc[fca, K - 1]; ess = sW.sum() ** 2 / (sW ** 2).sum(); esst = wtf.sum() ** 2 / (wtf ** 2).sum()
        for mth in ['naive', 'baseW', 'ipw', 'wcp_oracle', 'gcomp_tr', 'dr_tr', 'dr_tr_trunc', 'ipw_badpi',
                    'dr_tr_badpi', 'ipw_truepi', 'dr_tr_truepi', 'gcomp_tr2', 'dr_tr2', 'dr_tr2_trunc',
                    'dr_tr2_truepi', 'dr_tr2_badpi', 'gcomp_sel', 'dr_sel', 'dr_sel_trunc', 'dr_tr2_trunc_g', 'dr_sel_trunc_g', 'dr_sel_trunc_b', 'dr_tr_trunc_b', 'dr_tr2_badpi_trunc_b', 'oracle'] + MV_METHODS:
            qq = qte[mth] if mth in qte else np.full(len(Rcf), q[mth])
            fin = np.isfinite(qq)
            cov = np.mean(np.where(fin, Rcf <= qq, True))
            width = np.mean(2 * qq[fin]) if fin.any() else np.nan
            writer.writerow(meta + [rep, K, mth, f'{cov:.5f}', f'{width:.5f}', f'{1 - fin.mean():.5f}', flag.get(mth, 0),
                                    mc, f'{ess:.2f}', f'{esst:.2f}', f'{wtf.max() / wtf.sum():.5f}', '0', f'{rm:.5f}'])
        writer.writerow(meta + [rep, K, 'sd_level', f'{dr_sd(Wc, trunc, Qsel):.6g}', f'{len(rg)}', '0', 0, mc, f'{ess:.2f}', f'{esst:.2f}', '0', '0', f'{rm:.5f}'])
        for nm_, (L_, c_, s_, fe_) in ba.items():
            writer.writerow(meta + [rep, K, 'ba_' + nm_, f'{L_:.6g}', f'{c_:.6g}', f'{float(fe_):.1f}', 0, mc, f'{ess:.2f}', f'{esst:.2f}', f'{s_:.6g}', '0', f'{rm:.5f}'])
        writer.writerow(meta + [rep, K, 'trunc_level', f'{trunc:.6g}', f'{trunc_g:.6g}', '0', 0, mc, f'{ess:.2f}', f'{esst:.2f}', '0', '0', f'{rm:.5f}'])
        writer.writerow(meta + [rep, K, 'sel5_choice', f'{MODELS5.index(sel5):.1f}', 'nan', '0', 0, mc, f'{ess:.2f}',
                                f'{esst:.2f}', '0', '0', f'{rm:.5f}'])
        if K == 1:
            for nm_ in MODELS5:
                writer.writerow(meta + [rep, K, 'crps_' + nm_, f'{crps[nm_]:.6g}', 'nan', '0', 0, mc, f'{ess:.2f}',
                                        f'{esst:.2f}', '0', '0', f'{rm:.5f}'])
        writer.writerow(meta + [rep, K, 'sel_is_tr2', f'{float(sel == "tr2"):.1f}', 'nan', '0', 0, mc, f'{ess:.2f}',
                                f'{esst:.2f}', '0', f"{crps['tr2'] - crps['tr']:.3f}", f'{rm:.5f}'])


MV_METHODS = (['dr_tr2_trunc_b'] + [p_ + nm_ + s_ for nm_ in NEW + ['sel5'] for p_, s_ in
                                    (('gcomp_', ''), ('dr_', ''), ('dr_', '_trunc'), ('dr_', '_trunc_b'))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cohort', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=100); ap.add_argument('--rep_start', type=int, default=0)
    ap.add_argument('--n', type=int, default=6000); ap.add_argument('--n_test', type=int, default=8000)
    ap.add_argument('--t0', type=int, default=12); ap.add_argument('--kmax', type=int, default=6)
    ap.add_argument('--target', default='none')
    ap.add_argument('--seed', type=int, default=1); ap.add_argument('--dgp_seed', type=int, default=7)
    ap.add_argument('--msim', type=int, default=100)
    ap.add_argument('--gamma', type=float, default=1.0)
    ap.add_argument('--af', type=float, default=1.0); ap.add_argument('--ag', type=float, default=0.5)
    ap.add_argument('--as_', type=float, default=1.0); ap.add_argument('--noise', type=float, default=0.2)
    ap.add_argument('--gp_len', type=float, default=25.0)
    ap.add_argument('--f_vars', default='HR,Glucose,Resp')
    ap.add_argument('--h1_vars', default='BUN,Glucose,MAP'); ap.add_argument('--h2_vars', default='SBP,HCO3,Resp')
    ap.add_argument('--b1', type=float, default=-1.5); ap.add_argument('--b2', type=float, default=-1.5)
    ap.add_argument('--wy1', type=float, default=1.5); ap.add_argument('--wy2', type=float, default=1.0)
    ap.add_argument('--wx1', type=float, default=0.5); ap.add_argument('--wx2', type=float, default=0.5)
    ap.add_argument('--beta1', type=float, default=-1.0); ap.add_argument('--beta2', type=float, default=-1.0)
    ap.add_argument('--w1', type=int, default=20); ap.add_argument('--w2', type=int, default=20)
    args = ap.parse_args()
    c = np.load(args.cohort, allow_pickle=False)
    cohort = {'X': c['X'][:, :args.t0 + args.kmax + 1, :].astype(np.float64), 'S': c['S'].astype(np.float64),
              'names': c['names']}
    dgp = DGP(cohort, args)
    tg = {'none': [[0, 0]] * args.kmax, 't1first': [[1, 0]] + [[0, 0]] * (args.kmax - 1),
          'bothfirst': [[1, 1]] + [[0, 0]] * (args.kmax - 1)}[args.target]
    target = np.array(tg)
    # fix the scale of ybar3 used by the policy on a reference draw (same for all repetitions)
    ref = np.random.default_rng([args.seed, 999999]).permutation(dgp.N)[:5000]
    dgp.factual(np.random.default_rng(0), ref, dgp.untreated(np.random.default_rng(1), ref))
    meta = ['pn19', f'{args.gamma:.2f}', args.dgp_seed, 0, args.t0, args.target, f'{args.b1:.2f}', 0,
            f'{args.noise:.3f}', 'ridge', args.n, args.n_test, args.seed]
    new = not os.path.exists(args.out)
    with open(args.out, 'a', newline='') as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(['policy', 'gamma', 'win', 'incl', 't0', 'target', 'c0', 'score', 'noise', 'mu_model', 'n',
                        'n_test', 'seed', 'rep', 'K', 'method', 'coverage', 'width_cm', 'frac_inf', 'flag',
                        'followers_cal', 'ess_est', 'ess_true', 'maxw_share_true', 'sd_log_ratio', 'mu_rmse_cf'])
        t_start = time.time()
        for rep in range(args.rep_start, args.reps):
            run_rep(dgp, args, rep, target, w, meta)
            fh.flush()
            print(f'rep {rep} done ({time.time() - t_start:.0f} s)', file=sys.stderr, flush=True)


if __name__ == '__main__':
    main()
