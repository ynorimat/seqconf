/*
 * seqconf_main.c  (v3 of tumor_seq_conformal.c; main-experiment version, 2026-12-18)
 *
 * Counterfactual prediction intervals for a fixed treatment SEQUENCE on the tumour-growth simulator
 * (C port in tumor_sim.h; behaviour policy reads each patient's own history).
 *
 * Changes from v2 (tumor_seq_conformal.c):
 *  - repetitions are the outer loop: each repetition simulates its units once to day T0 + Kmax and
 *    re-uses them for every horizon K = 1..Kmax (outcome at T0 + K, the path is the same prefix);
 *  - the point predictor mu can come from an external model (Causal Transformer) through files:
 *        MU_MODE=ols   (default) OLS on X_1 among training units that followed the target, refit per K
 *        MU_MODE=dump  write the histories of the nuisance / calibration / test units of every repetition
 *                      to $MU_DIR/units_rNNN.bin and stop (no calibration)
 *        MU_MODE=ext   read mu from $MU_DIR/mu_rNNN.bin (predicted tumour volume under the target
 *                      sequence for K = 1..Kmax); a CRC32 of the unit file is checked against the units
 *                      regenerated here, so the external predictions are tied to exactly these patients
 *  - test-set size NT is an argument (default 10000);
 *  - methods with a deliberately misspecified behaviour-policy model (features [1, d_k] only):
 *        ipw_badpi, dr_hist_badpi (double-robustness check: correct outcome model, wrong policy model);
 *  - extra columns: mu_rmse_cf (RMSE of mu against the counterfactual diameter on the test units) and
 *    coverage_p05 (5th percentile of the per-repetition coverage).
 *
 * Unit = patient alive (not dead, not recovered) at the origin day T0.  Decisions at days T0 .. T0+K-1
 * (step k = 0 .. K-1), outcome Y = tumour diameter (cm) at day T0+K.  Death (Y = 13) and recovery (Y = 0)
 * are absorbing; once absorbed, later actions are irrelevant and count as following the target
 * (their propensity factor is 1).
 * Score R = |Y - mu(X_1)| / s(X_1), s = d_T0 + 0.1 (relative error; SCORE=0 gives the absolute error).
 *
 * Calibration methods (nominal coverage 1 - ALPHA, marginal over the population at T0): see v2 header
 * (naive, baseW, ipw, wcp_oracle, wcp_capA/B, gcomp, dr, dr_trunc, tmle, dr_truepi, gcomp_sim, dr_sim,
 *  dr_sim_trunc, gcomp_hist, dr_hist, dr_hist_trunc, oracle) plus ipw_badpi and dr_hist_badpi.
 *
 * Build: gcc -O2 -ffp-contract=off -o seqconf_main seqconf_main.c -lm
 * Env  : MU_LABEL names the external predictor in the mu_model column (default "ct"; "ctlog" for the CT trained
 *        on log volume).
 *        REP_START / REP_END restrict the repetitions that are calibrated (all are still simulated, so a
 *        repetition always sees the same patients); RAW_OUT=file writes one row per repetition, K and method.
 * Run  : [MU_MODE=ols|dump|ext] [MU_DIR=dir] ./seqconf_main reps n gamma win incl t0 target Kmax c0 score seed
 *        noise_sd policy_mode [NT]
 *        target in {none, chemo1, radio1, both};  policy_mode 0 repository (mean diameter), 1 growth-triggered
 */
#include <stdio.h>
#include <time.h>
#include "tumor_sim.h"

#define KMAX 8
#define PMAX 12
#define G 48
#define GQ 28
#define ALPHA 0.1
#define BETA_A 0.005
#define BETA_B 0.02
#define TH 32          /* max T0 + 1 for the stored full history */

static double GAMMA = 2.0, C0 = 6.5; static int WIN = 15, INCL = 0, T0 = 15, SCORE = 1, KM = 5;
static int TGT[KMAX], TGT_CODE = 0;
#define HW 10          /* history window (days) for the growth-rate features */
#define HB (HW + 1)    /* stored history before T0 */

typedef struct {
    double d[KMAX + 1], dp[KMAX + 1];   /* diameter at T0+k and T0+k-1 */
    double m[KMAX], Cp[KMAX];           /* policy statistic and chemo concentration (day before) at decision k */
    double pcs[KMAX], prs[KMAX];        /* true policy probabilities at decision k (observed path) */
    unsigned char ac[KMAX], ar[KMAX];
    int absf;                           /* absorption day minus T0 on the factual path (KMAX + 1 if none by T0 + KM) */
    int absk;                           /* horizon-specific: absorbed at H_k iff k >= absk (K + 1 if never) */
    int type;
    double Y, Ycf, wcf, wtrue, s, mu, R, Rcf, Rp0;   /* Rp0: radio dose on the day before T0 */
    unsigned char M;                    /* followed the target through step K-1 */
    double yk[KMAX];                    /* per-step forecasts yhat_k(H_k) */
    double hV[HB + KMAX + 1], hC[HB + KMAX + 1], hR[HB + KMAX + 1];   /* volume, chemo conc., radio dose at days T0-HB .. T0+KM */
    double dcf[KMAX + 1], picf[KMAX];   /* test units: counterfactual diameters and target-action probabilities */
    int abscf;
    float xv[TH]; unsigned char xac[TH], xar[TH];   /* full history V[0..T0], actions at days 0..T0-1 (external predictor input) */
    float muext[KMAX];                  /* external point prediction (diameter) for K = 1..KM at index K-1 */
} Unit;

static inline double pi_of(double pc, double pr, int a) {
    int c = a & 1, r = (a >> 1) & 1;
    return (c ? pc : 1 - pc) * (r ? pr : 1 - pr);
}

/* simulate one unit to day T0 + KM (rejecting patients absorbed by T0); horizon-free quantities only */
static void gen_unit(Unit *u, int test) {
    static Draws D; static Path P, Q;
    int tend = T0 + KM;
    for (;;) {
        draw_all(&D, tend + 1);
        simulate(&D, &P, tend, 0, 0, NULL, GAMMA, WIN, INCL);
        if (P.abs_t >= 0 && P.abs_t <= T0) continue;
        break;
    }
    for (int k = 0; k <= KM; k++) { int t = T0 + k; u->d[k] = calc_diam(P.V[t]); u->dp[k] = calc_diam(P.V[t - 1]); }
    for (int k = 0; k < KM; k++) {
        int t = T0 + k;
        u->m[k] = P.ms[t]; u->Cp[k] = P.Cd[t - 1]; u->pcs[k] = P.pc[t]; u->prs[k] = P.pr[t]; u->ac[k] = P.ac[t]; u->ar[k] = P.ar[t];
    }
    u->absf = P.abs_t < 0 ? KMAX + 1 : P.abs_t - T0;
    u->Rp0 = P.Rd[T0 - 1];
    for (int i = 0; i <= HB + KM; i++) { int t = T0 - HB + i; u->hV[i] = P.V[t]; u->hC[i] = P.Cd[t]; u->hR[i] = P.Rd[t]; }
    u->type = D.P.type;
    u->s = SCORE ? u->d[0] + 0.1 : 1.0;
    for (int t = 0; t <= T0; t++) u->xv[t] = (float)P.V[t];
    for (int t = 0; t < T0; t++) { u->xac[t] = P.ac[t]; u->xar[t] = P.ar[t]; }
    if (test) {
        simulate(&D, &Q, tend, T0, KM, TGT, GAMMA, WIN, INCL);
        for (int k = 0; k <= KM; k++) u->dcf[k] = calc_diam(Q.V[T0 + k]);
        for (int k = 0; k < KM; k++) u->picf[k] = pi_of(Q.pc[T0 + k], Q.pr[T0 + k], TGT[k]);
        u->abscf = Q.abs_t < 0 ? KMAX + 1 : Q.abs_t - T0;
    }
}
/* horizon-specific quantities (identical to v2's make_unit with horizon K) */
static void set_K(Unit *u, int K, int test) {
    u->absk = u->absf < K + 1 ? u->absf : K + 1;
    u->Y = u->d[K];
    u->M = 1; u->wtrue = 1;
    for (int k = 0; k < K && k < u->absk; k++) {
        int a = u->ac[k] | (u->ar[k] << 1);
        if (a != TGT[k]) { u->M = 0; u->wtrue = 0; break; }
        u->wtrue /= pi_of(u->pcs[k], u->prs[k], TGT[k]);
    }
    if (test) {
        u->Ycf = u->dcf[K];
        double w = 1;
        for (int k = 0; k < K && k < u->abscf; k++) w /= u->picf[k];
        u->wcf = w;
    }
}

/* ---------------- unit files for an external point predictor ---------------- */
static uint32_t crc_tab[256];
static void crc_init(void) {
    for (uint32_t i = 0; i < 256; i++) { uint32_t c = i; for (int j = 0; j < 8; j++) c = c & 1 ? 0xEDB88320u ^ (c >> 1) : c >> 1; crc_tab[i] = c; }
}
static uint32_t crc32_buf(const unsigned char *b, size_t n) {   /* same as zlib.crc32 */
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; i++) c = crc_tab[(c ^ b[i]) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}
/* layout (little endian): int32 header[8] = {0x31555153 ("SQU1"), 1, n_nu, n_ca, n_te, T0, KM, rep};
   then, over the N = n_nu + n_ca + n_te units in that order: int8 type[N], float32 V[N][T0+1],
   uint8 chemo[N][T0], uint8 radio[N][T0] (actions at days 0 .. T0-1; day 0 never treated) */
static unsigned char *serialize_units(Unit *sets[3], const int sz[3], int rep, size_t *len) {
    int N = sz[0] + sz[1] + sz[2];
    size_t L = 32 + (size_t)N * (1 + 4 * (T0 + 1) + 2 * T0);
    unsigned char *b = malloc(L), *p = b;
    int32_t h[8] = {0x31555153, 1, sz[0], sz[1], sz[2], T0, KM, rep};
    memcpy(p, h, 32); p += 32;
    for (int s = 0; s < 3; s++) for (int i = 0; i < sz[s]; i++) *p++ = (unsigned char)(signed char)sets[s][i].type;
    for (int s = 0; s < 3; s++) for (int i = 0; i < sz[s]; i++) { memcpy(p, sets[s][i].xv, 4 * (T0 + 1)); p += 4 * (T0 + 1); }
    for (int s = 0; s < 3; s++) for (int i = 0; i < sz[s]; i++) { memcpy(p, sets[s][i].xac, T0); p += T0; }
    for (int s = 0; s < 3; s++) for (int i = 0; i < sz[s]; i++) { memcpy(p, sets[s][i].xar, T0); p += T0; }
    *len = L; return b;
}
/* mu file: int32 header[8] = {0x314D5153 ("SQM1"), 1, N, ntg, KM, rep, crc32 of the unit file, 0}, int32 codes[ntg]
   (0 none, 1 chemo1, 2 radio1, 3 both), then float32 vol[ntg][N][KM]: predicted tumour volume at T0 + K */
static int load_mu(const char *dir, Unit *sets[3], const int sz[3], int rep) {
    char fn[1024]; snprintf(fn, sizeof fn, "%s/mu_r%03d.bin", dir, rep);
    FILE *fp = fopen(fn, "rb"); if (!fp) { fprintf(stderr, "cannot open %s\n", fn); return 0; }
    int32_t h[8]; if (fread(h, 4, 8, fp) != 8 || h[0] != 0x314D5153) { fprintf(stderr, "bad header %s\n", fn); fclose(fp); return 0; }
    int N = sz[0] + sz[1] + sz[2], ntg = h[3];
    if (h[2] != N || h[4] != KM || h[5] != rep || ntg < 1 || ntg > 4) { fprintf(stderr, "shape mismatch %s\n", fn); fclose(fp); return 0; }
    size_t len; unsigned char *buf = serialize_units(sets, sz, rep, &len);
    uint32_t crc = crc32_buf(buf, len); free(buf);
    if ((uint32_t)h[6] != crc) { fprintf(stderr, "CRC mismatch %s: file %08x here %08x\n", fn, (uint32_t)h[6], crc); fclose(fp); return 0; }
    int32_t codes[4]; if (fread(codes, 4, ntg, fp) != (size_t)ntg) { fclose(fp); return 0; }
    int ti = -1; for (int j = 0; j < ntg; j++) if (codes[j] == TGT_CODE) ti = j;
    if (ti < 0) { fprintf(stderr, "target %d not in %s\n", TGT_CODE, fn); fclose(fp); return 0; }
    float *v = malloc(sizeof(float) * (size_t)N * KM);
    fseek(fp, 32 + 4L * ntg + (long)ti * N * KM * 4, SEEK_SET);
    if (fread(v, sizeof(float), (size_t)N * KM, fp) != (size_t)N * KM) { free(v); fclose(fp); return 0; }
    fclose(fp);
    size_t idx = 0;
    for (int s = 0; s < 3; s++) for (int i = 0; i < sz[s]; i++, idx++)
        for (int K = 1; K <= KM; K++) {
            double vol = v[idx * KM + K - 1];
            if (!(vol > 0)) vol = 0; if (vol > DEATH_VOL) vol = DEATH_VOL;
            sets[s][i].muext[K - 1] = (float)calc_diam(vol);
        }
    free(v);
    return 1;
}

/* ---------------- dense linear algebra, OLS and fractional logit ---------------- */
static int chol_solve(int p, double *H, const double *g, double *out) {
    for (int j = 0; j < p; j++)
        for (int l = 0; l <= j; l++) {
            double sum = H[j * p + l];
            for (int q = 0; q < l; q++) sum -= H[j * p + q] * H[l * p + q];
            if (j == l) { if (sum <= 1e-14) return 0; H[j * p + j] = sqrt(sum); }
            else H[j * p + l] = sum / H[l * p + l];
        }
    double y[PMAX];
    for (int j = 0; j < p; j++) { double sum = g[j]; for (int q = 0; q < j; q++) sum -= H[j * p + q] * y[q]; y[j] = sum / H[j * p + j]; }
    for (int j = p - 1; j >= 0; j--) { double sum = y[j]; for (int q = j + 1; q < p; q++) sum -= H[q * p + j] * out[q]; out[j] = sum / H[j * p + j]; }
    return 1;
}
static inline double lin(int p, const double *f, const double *b) { double e = 0; for (int j = 0; j < p; j++) e += f[j] * b[j]; return e; }
static long OLS_FALLBACK = 0;
static void ols_fit(int n, int p, const double *F, const double *y, double *beta) {
    double H[PMAX * PMAX] = {0}, g[PMAX] = {0};
    for (int j = 0; j < PMAX; j++) beta[j] = 0;
    if (n < 1) return;
    for (int i = 0; i < n; i++) { const double *f = F + (size_t)i * p; for (int j = 0; j < p; j++) { g[j] += f[j] * y[i]; for (int l = 0; l <= j; l++) H[j * p + l] += f[j] * f[l]; } }
    for (int j = 0; j < p; j++) H[j * p + j] += 1e-8 + 1e-6 * H[j * p + j];   /* tiny ridge; keeps all-zero columns solvable */
    if (!chol_solve(p, H, g, beta)) { OLS_FALLBACK++; double m = 0; for (int i = 0; i < n; i++) m += y[i]; for (int j = 0; j < p; j++) beta[j] = 0; beta[0] = m / n; }
}
#define RIDGE 1e-2
static double pll(int n, int p, const double *F, const double *y, const double *beta) {
    double ll = 0;
    for (int i = 0; i < n; i++) {
        double eta = lin(p, F + (size_t)i * p, beta);
        if (eta > 30) eta = 30; if (eta < -30) eta = -30;
        ll += y[i] * eta - log1p(exp(eta));
    }
    for (int j = 1; j < p; j++) ll -= 0.5 * RIDGE * beta[j] * beta[j];
    return ll;
}
static void logit_fit(int n, int p, const double *F, const double *y, double *beta) {
    for (int j = 0; j < PMAX; j++) beta[j] = 0;
    if (n < 1) return;
    double ybar = 0; for (int i = 0; i < n; i++) ybar += y[i]; ybar /= n;
    if (ybar < 1e-4) ybar = 1e-4; if (ybar > 1 - 1e-4) ybar = 1 - 1e-4;
    beta[0] = log(ybar / (1 - ybar));
    if (n < p + 2 || p == 1) return;
    double H[PMAX * PMAX], g[PMAX], dlt[PMAX], nb[PMAX];
    double cur = pll(n, p, F, y, beta);
    for (int it = 0; it < 60; it++) {
        memset(H, 0, sizeof H); memset(g, 0, sizeof g);
        for (int i = 0; i < n; i++) {
            const double *f = F + (size_t)i * p;
            double pr = sigm(lin(p, f, beta)), w = pr * (1 - pr), r = y[i] - pr;
            if (w < 1e-9) w = 1e-9;
            for (int j = 0; j < p; j++) { g[j] += f[j] * r; for (int l = 0; l <= j; l++) H[j * p + l] += w * f[j] * f[l]; }
        }
        H[0] += 1e-8;
        for (int j = 1; j < p; j++) { H[j * p + j] += RIDGE; g[j] -= RIDGE * beta[j]; }
        if (!chol_solve(p, H, g, dlt)) break;
        double step = 1, nl = cur; int ok = 0;
        for (int h = 0; h < 25; h++) {
            for (int j = 0; j < p; j++) nb[j] = beta[j] + step * dlt[j];
            nl = pll(n, p, F, y, nb);
            if (nl >= cur - 1e-12) { ok = 1; break; }
            step *= 0.5;
        }
        if (!ok) break;
        double mx = 0; for (int j = 0; j < p; j++) { if (fabs(nb[j] - beta[j]) > mx) mx = fabs(nb[j] - beta[j]); beta[j] = nb[j]; }
        cur = nl;
        if (mx < 1e-7) break;
    }
}

/* ---------------- feature maps ---------------- */
#define P_MU 8
static inline int feat_mu(const Unit *u, double *f) {      /* X_1 features (also e(X_1) and Q_0) */
    f[0] = 1; f[1] = u->d[0]; f[2] = u->d[0] * u->d[0]; f[3] = u->d[0] - u->dp[0]; f[4] = u->Cp[0];
    f[5] = u->type == 2; f[6] = u->type == 3; f[7] = u->m[0]; return P_MU;
}
#define P_YK 8
static inline int feat_yk(const Unit *u, int k, double *f) {   /* H_k features for the forecast yhat_k */
    f[0] = 1; f[1] = u->d[k]; f[2] = u->d[k] * u->d[k]; f[3] = u->d[k] - u->dp[k]; f[4] = u->Cp[k];
    f[5] = u->type == 2; f[6] = u->type == 3; f[7] = u->d[0]; return P_YK;
}
#define P_Q 7
static inline int feat_q(const Unit *u, int k, double *f) {    /* H_k features for Q_k(r), k >= 1 */
    double e = (u->yk[k] - u->mu) / u->s;
    f[0] = 1; f[1] = e; f[2] = e * e; f[3] = fabs(e); f[4] = u->d[k] / u->s; f[5] = u->type == 2; f[6] = u->type == 3; return P_Q;
}
static inline int featQ(const Unit *u, int k, double *f) { return k == 0 ? feat_mu(u, f) : feat_q(u, k, f); }
#define P_PI 3
static inline int feat_pi(const Unit *u, int k, double *f) { f[0] = 1; f[1] = u->m[k]; f[2] = u->d[k]; return P_PI; }
#define P_PIB 2   /* deliberately misspecified policy model: ignores the policy statistic */
static inline int feat_pib(const Unit *u, int k, double *f) { f[0] = 1; f[1] = u->d[k]; return P_PIB; }

typedef struct { double v, w; } SW;
static int cmp_sw(const void *a, const void *b) { double x = ((const SW *)a)->v, y = ((const SW *)b)->v; return (x > y) - (x < y); }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
static double cross(const double *rg, const double *th_raw, double level, int *flag) {
    double th[G]; memcpy(th, th_raw, sizeof th); qsort(th, G, sizeof(double), cmp_d);   /* monotone rearrangement */
    if (th[0] >= level) { *flag = 1; return rg[0]; }
    for (int j = 1; j < G; j++)
        if (th[j] >= level) { double t = (level - th[j - 1]) / (th[j] - th[j - 1] + 1e-15); return rg[j - 1] + t * (rg[j] - rg[j - 1]); }
    *flag = 2; return HUGE_VAL;   /* v7 (2026-12-19): never reaches the level on the finite grid -> +infinity, as in Algorithm 1
                                     (v6 and earlier returned the largest grid point) */
}
static double wq(const SW *sw, const double *cum, int c, double t, double level) {
    double thr = level * (cum[c - 1] + t);
    if (cum[c - 1] < thr) return HUGE_VAL;
    int lo = 0, hi = c - 1;
    while (lo < hi) { int mid = (lo + hi) / 2; if (cum[mid] >= thr) hi = mid; else lo = mid + 1; }
    return sw[lo].v;
}
static inline double logit_(double p) { if (p < 1e-6) p = 1e-6; if (p > 1 - 1e-6) p = 1 - 1e-6; return log(p / (1 - p)); }

/* ---------------- state-transition model for Q_k(r) (parametric g-formula) ---------------- */
static uint64_t mc_s = 1;   /* separate stream so the other methods keep their random numbers */
static inline uint64_t mc_next(void) { uint64_t z = (mc_s += 0x9e3779b97f4a7c15ULL); z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; return z ^ (z >> 31); }
#define P_TR 10
#define P_TRB 3
#define MSIM 200
static inline double lvol(double d) { return log(calc_volume(d)); }
static inline int feat_tr(double lv, double gp, double Cp, double Rp, double Ct, double dt, int type, double *f, int bad) {
    if (bad) { f[0] = 1; f[1] = Ct; f[2] = dt; return P_TRB; }   /* ignores the tumour size and its growth history */
    f[0] = 1; f[1] = lv; f[2] = gp; f[3] = Cp; f[4] = Rp; f[5] = Ct; f[6] = dt; f[7] = type == 2; f[8] = type == 3; f[9] = dt * (type == 1); return P_TR;
}
/* Q_k(r_j) for all grid points: forward simulation from H_k under the target actions k..K-1 */
static void sim_Q(const Unit *u, int k, int K, const double *b, const double *res, int nres, int bad, const double *rg, float *out) {
    int cnt[G + 1]; memset(cnt, 0, sizeof cnt);
    double lv0 = lvol(u->d[k]), gp0 = lv0 - lvol(u->dp[k]), Cp0 = u->Cp[k], Rp0 = k == 0 ? u->Rp0 : 2.0 * u->ar[k - 1];
    double lvcap = log(DEATH_VOL), f[PMAX];
    for (int m = 0; m < MSIM; m++) {
        double lv = lv0, gp = gp0, Cp = Cp0, Rp = Rp0;
        for (int j = k; j < K; j++) {
            double Ct = 0.5 * Cp + 5.0 * (TGT[j] & 1), dt = 2.0 * ((TGT[j] >> 1) & 1);
            int p = feat_tr(lv, gp, Cp, Rp, Ct, dt, u->type, f, bad);
            double g = lin(p, f, b) + res[mc_next() % (uint64_t)nres];
            lv += g; gp = g; Cp = Ct; Rp = dt;
            if (lv >= lvcap) { lv = lvcap; break; }
        }
        double sc = fabs(calc_diam(exp(lv)) - u->mu) / u->s;
        int lo = 0, hi = G; while (lo < hi) { int mid = (lo + hi) / 2; if (rg[mid] >= sc) hi = mid; else lo = mid + 1; }
        cnt[lo]++;
    }
    int acc = 0; for (int j = 0; j < G; j++) { acc += cnt[j]; out[j] = (float)acc / MSIM; }
}
/* multi-day history version: window of the last HW daily growths with the chemo concentration and radio dose of the day before */
#define P_TH 12
typedef struct { double g[HW], c[HW], r[HW]; int pos; } Win;
static inline int hidx(int t) { return t - (T0 - HB); }
static void win_init(Win *w, const Unit *u, int k) {          /* window ending at day T0 + k */
    int t = T0 + k;
    for (int i = 0; i < HW; i++) { int ix = hidx(t - HW + 1 + i); w->g[i] = log(u->hV[ix]) - log(u->hV[ix - 1]); w->c[i] = u->hC[ix - 1]; w->r[i] = u->hR[ix - 1]; }
    w->pos = 0;
}
static inline void win_push(Win *w, double g, double c, double r) { w->g[w->pos] = g; w->c[w->pos] = c; w->r[w->pos] = r; w->pos = (w->pos + 1) % HW; }
static inline int feat_th(double lv, const Win *w, double Cp, double Rp, double Ct, double dt, int type, double *f) {
    double sg = 0, sc = 0; int n0 = 0;
    for (int i = 0; i < HW; i++) if (w->r[i] == 0) { sg += w->g[i]; sc += w->c[i]; n0++; }
    if (n0 == 0) { for (int i = 0; i < HW; i++) { sg += w->g[i]; sc += w->c[i]; } n0 = HW; }
    double gp = w->g[(w->pos + HW - 1) % HW];
    double w0 = (double)n0 / HW;   /* share of usable days: lets the fit trust the growth mean less when it rests on few days */
    f[0] = 1; f[1] = lv; f[2] = sg / n0; f[3] = sc / n0; f[4] = gp; f[5] = Cp; f[6] = Rp; f[7] = Ct; f[8] = dt; f[9] = dt * (type == 1); f[10] = (sg / n0) * w0; f[11] = w0;
    return P_TH;
}
static void sim_Qh(const Unit *u, int k, int K, const double *b, const double *res, int nres, const double *rg, float *out) {
    int cnt[G + 1]; memset(cnt, 0, sizeof cnt);
    Win w0; win_init(&w0, u, k);
    int ix = hidx(T0 + k);
    double lv0 = log(u->hV[ix]), Cp0 = u->hC[ix - 1], Rp0 = u->hR[ix - 1], lvcap = log(DEATH_VOL), f[PMAX];
    for (int m = 0; m < MSIM; m++) {
        Win w = w0; double lv = lv0, Cp = Cp0, Rp = Rp0;
        for (int j = k; j < K; j++) {
            double Ct = 0.5 * Cp + 5.0 * (TGT[j] & 1), dt = 2.0 * ((TGT[j] >> 1) & 1);
            feat_th(lv, &w, Cp, Rp, Ct, dt, u->type, f);
            double g = lin(P_TH, f, b) + res[mc_next() % (uint64_t)nres];
            lv += g; win_push(&w, g, Ct, dt); Cp = Ct; Rp = dt;
            if (lv >= lvcap) { lv = lvcap; break; }
        }
        double sc = fabs(calc_diam(exp(lv)) - u->mu) / u->s;
        int lo = 0, hi = G; while (lo < hi) { int mid = (lo + hi) / 2; if (rg[mid] >= sc) hi = mid; else lo = mid + 1; }
        cnt[lo]++;
    }
    int acc = 0; for (int j = 0; j < G; j++) { acc += cnt[j]; out[j] = (float)acc / MSIM; }
}


enum { NAIVE, BASEW, IPW, WCP_ORACLE, WCP_CAPA, WCP_CAPB, GCOMP, DR, DR_TRUNC, TMLE, DR_TRUEPI, GCOMP_SIM, DR_SIM, DR_SIM_TRUNC,
       GCOMP_HIST, DR_HIST, DR_HIST_TRUNC, IPW_BADPI, DR_HIST_BADPI, DR_HIST_BADPI_TRUNC, DR_SIM_TRUNC_G, DR_HIST_TRUNC_G, DR_SIM_TRUNC_B, DR_HIST_TRUNC_B, DR_HIST_BADPI_TRUNC_B, DR_SIM_ALG1, DR_HIST_ALG1,
       GCOMP_SIM_ALG1, DR_SIM_ROOT, DR_SIM_INF_ALG1, GCOMP_HIST_ALG1, DR_HIST_ROOT, DR_HIST_INF_ALG1, ORACLE, NM };
static const char *NAME[NM] = { "naive", "baseW", "ipw", "wcp_oracle", "wcp_capA", "wcp_capB", "gcomp", "dr", "dr_trunc", "tmle", "dr_truepi",
                                "gcomp_sim", "dr_sim", "dr_sim_trunc", "gcomp_hist", "dr_hist", "dr_hist_trunc", "ipw_badpi", "dr_hist_badpi", "dr_hist_badpi_trunc",
                                "dr_sim_trunc_g", "dr_hist_trunc_g", "dr_sim_trunc_b", "dr_hist_trunc_b", "dr_hist_badpi_trunc_b", "dr_sim_alg1", "dr_hist_alg1",
                                "gcomp_sim_alg1", "dr_sim_root", "dr_sim_inf_alg1", "gcomp_hist_alg1", "dr_hist_root", "dr_hist_inf_alg1", "oracle" };
/* v4 (2026-12-19): *_trunc_g round the truncation level down to the grid {2^(j/4)}; SKIP_ICE=1 skips the ICE/TMLE
   estimators (gcomp, dr, dr_trunc, tmle, dr_truepi), which use no random numbers, to save time */
static int SKIP_ICE = 0;
/* v5 (2026-12-19): SD_OUT writes, per repetition and horizon, the largest standard deviation over the finite grid of the
   truncated estimating function (level L) for the two transition models, used to evaluate the sampling terms of Theorem 2 */
/* v9 (2026-12-27): RSCP_OUT writes the comparison with the second procedure (RSCP) of Paul, Kuchibhotla and Tchetgen Tchetgen
   (arXiv 2508.15489), see rscp() below; SKIP_BA=1 skips the bound-aware estimators (*_trunc_b), which use no random numbers.
   Neither changes any other output. */
static int SKIP_BA = 0;
static inline int skipped(int a) { return (SKIP_ICE && (a == GCOMP || a == DR || a == DR_TRUNC || a == TMLE || a == DR_TRUEPI))
                                       || (SKIP_BA && (a == DR_SIM_TRUNC_B || a == DR_HIST_TRUNC_B || a == DR_HIST_BADPI_TRUNC_B)); }
/* v6 (2026-12-19): bound-aware truncation level. L_hat is the largest L in LAM = {2^(t/4)}, t = -8..48, whose
   Bernstein sampling term sigma_hat_L sqrt(2u/n) + (1 + 2KL) u / (3n) is at most ETA_B, with u = log(|LAM| |G| / DELTA_B)
   and |G| = G + 1 (the grid plus +infinity), as in the remark on data-driven levels; sigma_hat_L is the largest standard
   deviation over the finite grid of the truncated estimating function on the calibration sample. If no level qualifies,
   the smallest one is used. */
#define NLAM 57
#define ETA_B 0.05
#define DELTA_B 0.005
static double phi_unit(const Unit *u, int i, int K, const double *Wm, const float *Q, const double *rg, int j, double L) {
    double m0 = Q[(size_t)i * KMAX * G + j], tt = m0, mk = m0;
    for (int k = 0; k < K; k++) {
        if (k >= u->absk) break;
        double W = Wm[(size_t)i * KMAX + k]; if (W == 0) break;
        double nx = (k == K - 1 || k + 1 >= u->absk) ? (double)(u->R <= rg[j]) : Q[((size_t)i * KMAX + k + 1) * G + j];
        tt += (W > L ? L : W) * (nx - mk); mk = nx;
    }
    return tt;
}
static void bound_aware(int n, int K, const Unit *ca, const double *Wm, const float *Q, const double *rg, double *th,
                        double *Lsel, double *csel, double *ssel, int *feas) {
    double u = log((double)NLAM * (G + 1) / DELTA_B);
    int bi = -1; double bc = 0, bs = 0, c0 = 0, s0 = 0;
    for (int t = 0; t < NLAM; t++) {
        double L = pow(2.0, (t - 8) / 4.0), sdm = 0;
        for (int j = 0; j < G; j++) {
            double s1 = 0, s2 = 0;
            for (int i = 0; i < n; i++) { double v = phi_unit(&ca[i], i, K, Wm, Q, rg, j, L); s1 += v; s2 += v * v; }
            double var = (s2 - s1 * s1 / n) / (n - 1.0); double sd = sqrt(var > 0 ? var : 0); if (sd > sdm) sdm = sd;
        }
        double c = sdm * sqrt(2 * u / n) + (1 + 2.0 * K * L) * u / (3.0 * n);
        if (t == 0) { c0 = c; s0 = sdm; }
        if (c <= ETA_B) { bi = t; bc = c; bs = sdm; }
    }
    *feas = bi >= 0; if (bi < 0) { bi = 0; bc = c0; bs = s0; }
    double L = pow(2.0, (bi - 8) / 4.0);
    for (int j = 0; j < G; j++) { double s1 = 0; for (int i = 0; i < n; i++) s1 += phi_unit(&ca[i], i, K, Wm, Q, rg, j, L); th[j] = s1 / n; }
    *Lsel = L; *csel = bc; *ssel = bs;
}
/* RSCP for a treatment sequence with the whole population as target.
 *   initial threshold s0: root over the grid of the estimating function without its last (indicator) term, on the training sample
 *   (independent of the nuisance and calibration samples);
 *   frozen function on the calibration sample, with a_k = min(W_k, L), a_0 = 1:
 *       phi_r(Z) = m_1(s0) + sum_k a_k { m_{k+1}(s0) - m_k(s0) },  the last m_{k+1} being 1{R <= r};
 *   phi_r is nondecreasing in r and phi_r >= -(B - 1) for every trajectory when a_k <= B, so the threshold is
 *       q = inf { r : sum_i phi_r(Z_i) - (B - 1) >= (1 - ALPHA)(n + 1) }     (+infinity if there is none).
 *   L = HUGE_VAL gives RSCP itself, B is then the largest weight; L finite gives the version with truncated weights, B = L. */
static double interpQ(const float *r, const double *rg, double s) {
    if (s <= rg[0]) return r[0];
    if (s >= rg[G - 1]) return r[G - 1];
    int lo = 0, hi = G - 1; while (hi - lo > 1) { int m = (lo + hi) / 2; if (rg[m] <= s) lo = m; else hi = m; }
    double t = (s - rg[lo]) / (rg[hi] - rg[lo]); return r[lo] + t * (r[hi] - r[lo]);
}
static double first_root(const double *rg, const double *th, double level) {   /* smallest root, no rearrangement (RSP and s0) */
    if (th[0] >= level) return rg[0];
    for (int j = 1; j < G; j++) if (th[j] >= level) { double t = (level - th[j - 1]) / (th[j] - th[j - 1] + 1e-15); return rg[j - 1] + t * (rg[j] - rg[j - 1]); }
    return HUGE_VAL;
}
/* v11 (2026-12-31): Algorithm 1 as printed with the levels sqrt(n) (*_root) and +infinity (*_inf_alg1), and g-computation with the same first
   grid crossing (gcomp_*_alg1). They use no random numbers and change no other output. */
/* v10 (2026-12-28): Algorithm 1 as printed: smallest grid point at which the running maximum reaches the level, no interpolation */
static double alg1(const double *rg, const double *th, double level, int *flag) {
    for (int j = 0; j < G; j++) if (th[j] >= level) { *flag = j == 0; return rg[j]; }
    *flag = 2; return HUGE_VAL;
}
static double rscp(int n, int K, const Unit *tr, const double *Wtr, const float *Qtr, const Unit *ca, const double *Wca, const float *Qca,
                   const double *rg, double L, double B, double *s0, double *gs0, int *flag, SW *buf) {
    double g1[G];
    for (int j = 0; j < G; j++) {
        double sum = 0;
        for (int i = 0; i < n; i++) {
            const Unit *u = &tr[i]; double mk = Qtr[(size_t)i * KMAX * G + j]; sum += mk;
            for (int k = 0; k < K; k++) {
                if (k >= u->absk) break;
                double W = Wtr[(size_t)i * KMAX + k]; if (W == 0) break;
                if (k == K - 1 || k + 1 >= u->absk) break;                       /* the indicator term is left out */
                double nx = Qtr[((size_t)i * KMAX + k + 1) * G + j]; sum += (W > L ? L : W) * (nx - mk); mk = nx;
            }
        }
        g1[j] = sum / n;
    }
    double s = first_root(rg, g1, 1 - ALPHA); if (s > rg[G - 1]) s = rg[G - 1];
    *s0 = s; *flag = 0;
    double A = 0, gm = 0; int c = 0;
    for (int i = 0; i < n; i++) {
        const Unit *u = &ca[i]; double mk = interpQ(Qca + (size_t)i * KMAX * G, rg, s); A += mk; gm += mk;
        for (int k = 0; k < K; k++) {
            if (k >= u->absk) break;
            double W = Wca[(size_t)i * KMAX + k]; if (W == 0) break;
            double a = W > L ? L : W;
            if (k == K - 1 || k + 1 >= u->absk) { A -= a * mk; buf[c].v = u->R; buf[c].w = a; c++; break; }
            double nx = interpQ(Qca + ((size_t)i * KMAX + k + 1) * G, rg, s); A += a * (nx - mk); mk = nx;
        }
    }
    *gs0 = gm / n;
    double need = (1 - ALPHA) * (n + 1) + (B - 1) - A;
    if (need <= 0) { *flag = 1; return 0; }
    qsort(buf, c, sizeof(SW), cmp_sw);
    double cum = 0;
    for (int i = 0; i < c; i++) { cum += buf[i].w; if (cum >= need && (i == c - 1 || buf[i + 1].v > buf[i].v)) return buf[i].v; }
    *flag = 2; return HUGE_VAL;
}
static int cmp_dd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 100;
    int n = argc > 2 ? atoi(argv[2]) : 5000;
    if (argc > 3) GAMMA = atof(argv[3]);
    if (argc > 4) WIN = atoi(argv[4]);
    if (argc > 5) INCL = atoi(argv[5]);
    if (argc > 6) T0 = atoi(argv[6]);
    const char *tg = argc > 7 ? argv[7] : "none";
    KM = argc > 8 ? atoi(argv[8]) : 5; if (KM > KMAX) KM = KMAX;
    if (argc > 9) C0 = atof(argv[9]);
    if (argc > 10) SCORE = atoi(argv[10]);
    uint64_t sd = argc > 11 ? strtoull(argv[11], NULL, 10) : 20261219ULL;
    if (argc > 12) NOISE_SD = atof(argv[12]);
    if (argc > 13) POL_MODE = atoi(argv[13]);
    int NT = argc > 14 ? atoi(argv[14]) : 10000;
    const char *mm = getenv("MU_MODE"); int MU = 0;   /* 0 ols, 1 dump, 2 ext */
    if (mm && !strcmp(mm, "dump")) MU = 1; else if (mm && !strcmp(mm, "ext")) MU = 2; else if (mm && !strcmp(mm, "dumpfull")) MU = 3;
    const char *mdir = getenv("MU_DIR"); if (!mdir) mdir = ".";
    const char *mlab = getenv("MU_LABEL"); if (!mlab || !*mlab) mlab = "ct";   /* name of the external predictor in the output */
    int R0 = getenv("REP_START") ? atoi(getenv("REP_START")) : 0, R1 = getenv("REP_END") ? atoi(getenv("REP_END")) : reps;
    FILE *raw = getenv("RAW_OUT") ? fopen(getenv("RAW_OUT"), "w") : NULL;
    SKIP_ICE = getenv("SKIP_ICE") && atoi(getenv("SKIP_ICE"));
    FILE *diag = getenv("DIAG_OUT") ? fopen(getenv("DIAG_OUT"), "w") : NULL;
    if (diag) fprintf(diag, "rep,K,followers_cal,trunc,trunc_g\n");
    FILE *sdo = getenv("SD_OUT") ? fopen(getenv("SD_OUT"), "w") : NULL;
    if (sdo) fprintf(sdo, "rep,K,n,G_finite,trunc,sd_max_sim,sd_max_hist\n");
    FILE *bao = getenv("BA_OUT") ? fopen(getenv("BA_OUT"), "w") : NULL;
    if (bao) fprintf(bao, "rep,K,n,which,L_hat,c_hat,sd_hat,feasible,trunc_q99\n");
    SKIP_BA = getenv("SKIP_BA") && atoi(getenv("SKIP_BA"));
    FILE *rso = getenv("RSCP_OUT") ? fopen(getenv("RSCP_OUT"), "w") : NULL;
    if (rso) fprintf(rso, "rep,K,n,model,weights,method,L,B,s0,gcomp_at_s0,q,coverage,width_cm,flag,followers_cal,ess_est,ess_true\n");
    if (raw) fprintf(raw, "policy,gamma,win,incl,t0,target,c0,score,noise,mu_model,n,n_test,seed,rep,K,method,coverage,width_cm,frac_inf,flag,"
                          "followers_cal,ess_est,ess_true,maxw_share_true,sd_log_ratio,mu_rmse_cf\n");
    if (T0 + 1 > TH || T0 < HB + 1) { fprintf(stderr, "T0 out of range\n"); return 1; }
    for (int k = 0; k < KMAX; k++) {
        if (!strcmp(tg, "none")) { TGT[k] = 0; TGT_CODE = 0; }
        else if (!strcmp(tg, "chemo1")) { TGT[k] = k == 0 ? 1 : 0; TGT_CODE = 1; }
        else if (!strcmp(tg, "radio1")) { TGT[k] = k == 0 ? 2 : 0; TGT_CODE = 2; }
        else if (!strcmp(tg, "both")) { TGT[k] = 3; TGT_CODE = 3; }
        else { fprintf(stderr, "unknown target\n"); return 1; }
    }
    crc_init(); sim_init(); POL_C0 = C0; seed_rng(sd);
    Unit *tr = malloc(sizeof(Unit) * n), *nu = malloc(sizeof(Unit) * n), *ca = malloc(sizeof(Unit) * n), *te = malloc(sizeof(Unit) * NT);
    double *F = malloc(sizeof(double) * (size_t)(n > NT ? n : NT) * PMAX), *yv = malloc(sizeof(double) * (n > NT ? n : NT));
    SW *sE = malloc(sizeof(SW) * n), *sT = malloc(sizeof(SW) * n), *sB = malloc(sizeof(SW) * n), *wv = malloc(sizeof(SW) * n), *sEb = malloc(sizeof(SW) * n);
    double *cumE = malloc(sizeof(double) * n), *cumT = malloc(sizeof(double) * n), *cumB = malloc(sizeof(double) * n), *cumEb = malloc(sizeof(double) * n);
    double *Wc = malloc(sizeof(double) * (size_t)n * KMAX), *Wt = malloc(sizeof(double) * (size_t)n * KMAX), *Wb = malloc(sizeof(double) * (size_t)n * KMAX);
    double *Qn = malloc(sizeof(double) * n), *Q0 = malloc(sizeof(double) * n);
    double *tRs = malloc(sizeof(double) * NT), *rr = malloc(sizeof(double) * n);
    double *FT = malloc(sizeof(double) * (size_t)n * KMAX * PMAX), *yt = malloc(sizeof(double) * (size_t)n * KMAX), *res[2];
    res[0] = malloc(sizeof(double) * (size_t)n * KMAX); res[1] = malloc(sizeof(double) * (size_t)n * KMAX);
    float *Qs[2]; Qs[0] = malloc(sizeof(float) * (size_t)n * KMAX * G); Qs[1] = malloc(sizeof(float) * (size_t)n * KMAX * G);
    float *Qtr[2] = {NULL, NULL}; double *Wtr[3] = {NULL, NULL, NULL};   /* training sample: regressions and weights (est., true, wrong policy) */
    if (rso) { for (int j = 0; j < 2; j++) Qtr[j] = malloc(sizeof(float) * (size_t)n * KMAX * G); for (int j = 0; j < 3; j++) Wtr[j] = malloc(sizeof(double) * (size_t)n * KMAX); }
    /* accumulators per horizon */
    static double cs[KMAX + 1][NM], cs2[KMAX + 1][NM], ws[KMAX + 1][NM], wn[KMAX + 1][NM], fl[KMAX + 1][NM];
    static double msum[KMAX + 1], esum[KMAX + 1], etsum[KMAX + 1], mxsum[KMAX + 1], lrsum[KMAX + 1], rmsum[KMAX + 1];
    static int used[KMAX + 1];
    double *covr = malloc(sizeof(double) * (size_t)(KMAX + 1) * NM * reps);
    Unit *sets[3] = {nu, ca, te}; int sz[3] = {n, n, NT};
    time_t t_start = time(NULL);

    for (int rep = 0; rep < reps && rep < R1; rep++) {
        for (int i = 0; i < n; i++) { gen_unit(&tr[i], 0); gen_unit(&nu[i], 0); gen_unit(&ca[i], 0); }
        for (int t = 0; t < NT; t++) gen_unit(&te[t], 1);
        if (rep < R0 || rep >= R1) continue;   /* units are still generated so that every repetition keeps its random numbers */
        if (MU == 1) {
            size_t len; unsigned char *buf = serialize_units(sets, sz, rep, &len);
            char fn[1024]; snprintf(fn, sizeof fn, "%s/units_r%03d.bin", mdir, rep);
            FILE *fp = fopen(fn, "wb"); if (!fp) { fprintf(stderr, "cannot write %s\n", fn); return 1; }
            fwrite(buf, 1, len, fp); fclose(fp);
            fprintf(stderr, "rep %d: %s crc %08x\n", rep, fn, crc32_buf(buf, len)); free(buf);
            continue;
        }
        if (MU == 3) {   /* v8: everything a calibration in another language needs, for the splits train, nuisance, calibration, test */
            char fn[1024]; snprintf(fn, sizeof fn, "%s/full_r%03d.bin", mdir, rep);
            FILE *fp = fopen(fn, "wb"); if (!fp) { fprintf(stderr, "cannot write %s\n", fn); return 1; }
            int32_t h[8] = {0x46555153, 1, n, NT, T0, KM, rep, TGT_CODE}; fwrite(h, 4, 8, fp);
            Unit *all[4] = {tr, nu, ca, te}; int sa[4] = {n, n, n, NT};
            for (int s = 0; s < 4; s++) for (int i = 0; i < sa[s]; i++) {
                Unit *u = &all[s][i]; float v[1 + 1 + TH + 8 * KMAX + 8]; int p = 0;
                v[p++] = u->type; v[p++] = u->absf;
                for (int t = 0; t <= T0; t++) v[p++] = u->xv[t];
                for (int k = 1; k <= KM; k++) v[p++] = (float)u->hV[HB + k];
                for (int t = 0; t < T0; t++) v[p++] = u->xac[t] + 2 * u->xar[t];
                for (int k = 0; k < KM; k++) v[p++] = u->ac[k] + 2 * u->ar[k];
                for (int k = 0; k < KM; k++) v[p++] = (float)u->m[k];
                for (int k = 0; k < KM; k++) v[p++] = (float)u->pcs[k];
                for (int k = 0; k < KM; k++) v[p++] = (float)u->prs[k];
                for (int k = 1; k <= KM; k++) v[p++] = s == 3 ? (float)u->dcf[k] : NAN;
                fwrite(v, 4, p, fp);
            }
            fclose(fp); continue;
        }
        if (MU == 2 && !load_mu(mdir, sets, sz, rep)) { fprintf(stderr, "external mu unavailable for rep %d\n", rep); return 2; }
        if (MU == 2 && getenv("DBG_MU")) {   /* with a persistence forecast, mu_K equals the diameter at T0 */
            double mx = 0; for (int s = 0; s < 3; s++) for (int i = 0; i < sz[s]; i++) for (int K = 1; K <= KM; K++) { double e = fabs(sets[s][i].muext[K - 1] - sets[s][i].d[0]); if (e > mx) mx = e; }
            fprintf(stderr, "rep %d: max |mu_ext - d_T0| = %.3g\n", rep, mx);
        }
        for (int K = 1; K <= KM; K++) {
            for (int i = 0; i < n; i++) { set_K(&tr[i], K, 0); set_K(&nu[i], K, 0); set_K(&ca[i], K, 0); }
            for (int t = 0; t < NT; t++) set_K(&te[t], K, 1);
            double f[PMAX];
            /* ---- point predictor mu(X_1) and per-step forecasts yhat_k on the training split ---- */
            double bmu[PMAX], byk[KMAX][PMAX];
            int c = 0;
            for (int i = 0; i < n; i++) if (tr[i].M) { feat_mu(&tr[i], F + (size_t)c * P_MU); yv[c] = tr[i].Y; c++; }
            if (c < 50) continue;
            ols_fit(c, P_MU, F, yv, bmu);
            for (int k = 1; k < K; k++) {
                c = 0;
                for (int i = 0; i < n; i++) if (tr[i].M && k < tr[i].absk) { feat_yk(&tr[i], k, F + (size_t)c * P_YK); yv[c] = tr[i].Y; c++; }
                ols_fit(c, P_YK, F, yv, byk[k]);
            }
            double rm = 0;
            for (int s = 0; s < 3; s++)
                for (int i = 0; i < sz[s]; i++) {
                    Unit *u = &sets[s][i];
                    feat_mu(u, f); u->mu = MU == 2 ? (double)u->muext[K - 1] : lin(P_MU, f, bmu); u->yk[0] = u->mu;
                    for (int k = 1; k < K; k++) { feat_yk(u, k, f); u->yk[k] = lin(P_YK, f, byk[k]); }
                    u->R = fabs(u->Y - u->mu) / u->s;
                    if (s == 2) { u->Rcf = fabs(u->Ycf - u->mu) / u->s; rm += (u->Ycf - u->mu) * (u->Ycf - u->mu); }
                }
            rm = sqrt(rm / NT);
            /* ---- nuisances on the nuisance split ---- */
            double bpc[KMAX][PMAX], bpr[KMAX][PMAX], be[PMAX], bpcb[KMAX][PMAX], bprb[KMAX][PMAX];
            for (int k = 0; k < K; k++) {
                c = 0; for (int i = 0; i < n; i++) if (k < nu[i].absk) { feat_pi(&nu[i], k, F + (size_t)c * P_PI); yv[c] = nu[i].ac[k]; c++; }
                logit_fit(c, P_PI, F, yv, bpc[k]);
                c = 0; for (int i = 0; i < n; i++) if (k < nu[i].absk) { feat_pi(&nu[i], k, F + (size_t)c * P_PI); yv[c] = nu[i].ar[k]; c++; }
                logit_fit(c, P_PI, F, yv, bpr[k]);
                c = 0; for (int i = 0; i < n; i++) if (k < nu[i].absk) { feat_pib(&nu[i], k, F + (size_t)c * P_PIB); yv[c] = nu[i].ac[k]; c++; }
                logit_fit(c, P_PIB, F, yv, bpcb[k]);
                c = 0; for (int i = 0; i < n; i++) if (k < nu[i].absk) { feat_pib(&nu[i], k, F + (size_t)c * P_PIB); yv[c] = nu[i].ar[k]; c++; }
                logit_fit(c, P_PIB, F, yv, bprb[k]);
            }
            for (int i = 0; i < n; i++) { feat_mu(&nu[i], F + (size_t)i * P_MU); yv[i] = nu[i].M; }
            logit_fit(n, P_MU, F, yv, be);
            /* one-day transition model of the log volume on units that took the target action (pooled over steps) */
            double btr[2][PMAX]; int nres[2] = {0, 0};
            mc_s = sd * 1000003ULL + (uint64_t)rep * 131ULL + (uint64_t)K;
            for (int spec = 0; spec < 2; spec++) {
                int cc = 0, p = spec ? P_TH : P_TR;
                for (int i = 0; i < n; i++) {
                    Unit *u = &nu[i];
                    for (int k = 0; k < K; k++) {
                        if (k + 1 >= u->absk) break;                 /* need H_k and H_{k+1} unabsorbed */
                        if ((u->ac[k] | (u->ar[k] << 1)) != TGT[k]) continue;
                        double Ct = 0.5 * u->Cp[k] + 5.0 * (TGT[k] & 1), dt = 2.0 * ((TGT[k] >> 1) & 1);
                        if (spec == 0) {
                            double lv = lvol(u->d[k]), gp = lv - lvol(u->dp[k]), Rp = k == 0 ? u->Rp0 : 2.0 * u->ar[k - 1];
                            feat_tr(lv, gp, u->Cp[k], Rp, Ct, dt, u->type, FT + (size_t)cc * p, 0);
                            yt[cc] = lvol(u->d[k + 1]) - lv;
                        } else {
                            Win w; win_init(&w, u, k); int ix = hidx(T0 + k); double lv = log(u->hV[ix]);
                            feat_th(lv, &w, u->hC[ix - 1], u->hR[ix - 1], Ct, dt, u->type, FT + (size_t)cc * p);
                            yt[cc] = log(u->hV[ix + 1]) - lv;
                        }
                        cc++;
                    }
                }
                ols_fit(cc, p, FT, yt, btr[spec]);
                for (int i = 0; i < cc; i++) res[spec][i] = yt[i] - lin(p, FT + (size_t)i * p, btr[spec]);
                nres[spec] = cc;
            }
            /* estimated cumulative path weights (0 after leaving the target; factor 1 once absorbed) */
            #define PIHAT(u, k) ({ double _f[PMAX]; feat_pi((u), (k), _f); double _p = pi_of(sigm(lin(P_PI, _f, bpc[k])), sigm(lin(P_PI, _f, bpr[k])), TGT[k]); _p < 1e-6 ? 1e-6 : _p; })
            #define PIHATB(u, k) ({ double _f[PMAX]; feat_pib((u), (k), _f); double _p = pi_of(sigm(lin(P_PIB, _f, bpcb[k])), sigm(lin(P_PIB, _f, bprb[k])), TGT[k]); _p < 1e-6 ? 1e-6 : _p; })
            /* grid of r: followers' (unweighted) score quantiles on the nuisance split, tail-geometric levels */
            c = 0; for (int i = 0; i < n; i++) if (nu[i].M) rr[c++] = nu[i].R;
            if (c < 50) continue;
            qsort(rr, c, sizeof(double), cmp_d);
            double rg[G];
            for (int j = 0; j < GQ; j++) { double lev = 1 - 0.6 * pow(0.002 / 0.6, (double)j / (GQ - 1)); int ix = (int)(lev * (c - 1)); rg[j] = rr[ix]; }
            { double top = 3.0 * rr[c - 1], base = rg[GQ - 1] > 1e-9 ? rg[GQ - 1] : 1e-9; if (top < 3 * base) top = 3 * base;
              for (int j = GQ; j < G; j++) rg[j] = base * exp(log(top / base) * (double)(j - GQ + 1) / (G - GQ)); }
            for (int j = 1; j < G; j++) if (rg[j] <= rg[j - 1]) rg[j] = rg[j - 1] * (1 + 1e-9) + 1e-12;
            /* ---- ICE fits of Q_k(r) = P(R(a) <= r | H_k) for every grid point ---- */
            static double bq[G][KMAX][PMAX];
            for (int j = 0; j < G && !SKIP_ICE; j++)
                for (int k = K - 1; k >= 0; k--) {
                    int p = k == 0 ? P_MU : P_Q; c = 0;
                    for (int i = 0; i < n; i++) {
                        Unit *u = &nu[i];
                        if (k >= u->absk) continue;
                        int ok = 1; for (int l = 0; l <= k && l < u->absk; l++) ok &= ((u->ac[l] | (u->ar[l] << 1)) == TGT[l]);
                        if (!ok) continue;
                        featQ(u, k, F + (size_t)c * p);
                        if (k == K - 1 || k + 1 >= u->absk) yv[c] = u->R <= rg[j];
                        else { featQ(u, k + 1, f); yv[c] = sigm(lin(P_Q, f, bq[j][k + 1])); }
                        c++;
                    }
                    logit_fit(c, p, F, yv, bq[j][k]);
                }
            /* ---- calibration split ---- */
            int mc = 0; for (int i = 0; i < n; i++) mc += ca[i].M;
            if (mc < 30) continue;
            for (int i = 0; i < n; i++) {
                Unit *u = &ca[i]; double W = 1, Wbb = 1, Wtt = 1; int on = 1;
                for (int k = 0; k < K; k++) {
                    if (k < u->absk && on) {
                        if ((u->ac[k] | (u->ar[k] << 1)) == TGT[k]) { W /= PIHAT(u, k); Wbb /= PIHATB(u, k); Wtt /= pi_of(u->pcs[k], u->prs[k], TGT[k]); }
                        else { on = 0; W = 0; Wbb = 0; Wtt = 0; }
                    }
                    Wc[(size_t)i * KMAX + k] = W; Wb[(size_t)i * KMAX + k] = Wbb; Wt[(size_t)i * KMAX + k] = Wtt;
                }
            }
            c = 0; double sW = 0, sW2 = 0, tW = 0, tW2 = 0, tmx = 0;
            for (int i = 0; i < n; i++) if (ca[i].M) {
                Unit *u = &ca[i];
                double we = Wc[(size_t)i * KMAX + K - 1];
                feat_mu(u, f);
                sE[c].v = u->R; sE[c].w = we; sT[c].v = u->R; sT[c].w = u->wtrue; sB[c].v = u->R; sB[c].w = 1 / fmax(sigm(lin(P_MU, f, be)), 1e-6);
                sEb[c].v = u->R; sEb[c].w = Wb[(size_t)i * KMAX + K - 1];
                wv[c].v = we; wv[c].w = we; yv[c] = u->R; sW += we; sW2 += we * we; tW += u->wtrue; tW2 += u->wtrue * u->wtrue; if (u->wtrue > tmx) tmx = u->wtrue; c++;
            }
            double ess = sW * sW / sW2, esst = tW * tW / tW2;
            double l1 = 0, l2 = 0;   /* spread of log(true path weight * e_hat(X_1)): 0 means baseline weighting = path weighting */
            for (int i = 0; i < n; i++) if (ca[i].M) { feat_mu(&ca[i], f); double lr = log(ca[i].wtrue * fmax(sigm(lin(P_MU, f, be)), 1e-6)); l1 += lr; l2 += lr * lr; }
            double sdlr = sqrt(fmax(0, l2 / c - (l1 / c) * (l1 / c)));
            double q[NM]; int flag[NM] = {0};
            for (int a = 0; a < NM; a++) q[a] = 0;
            qsort(yv, c, sizeof(double), cmp_d);
            { int idx = (int)ceil((1 - ALPHA) * (c + 1)) - 1; q[NAIVE] = idx >= c ? HUGE_VAL : yv[idx]; }
            qsort(sE, c, sizeof(SW), cmp_sw); qsort(sT, c, sizeof(SW), cmp_sw); qsort(sB, c, sizeof(SW), cmp_sw); qsort(wv, c, sizeof(SW), cmp_sw); qsort(sEb, c, sizeof(SW), cmp_sw);
            { double a1 = 0, a2 = 0, a3 = 0, a4 = 0; for (int i = 0; i < c; i++) { a1 += sE[i].w; cumE[i] = a1; a2 += sT[i].w; cumT[i] = a2; a3 += sB[i].w; cumB[i] = a3; a4 += sEb[i].w; cumEb[i] = a4; } }
            double capA = wv[c - 1].v, capB = wv[c - 1].v, trunc = wv[(int)floor(0.99 * (c - 1))].v;
            double truncb;   /* v8 (2026-12-24): 0.99 quantile of the followers' weights under the misspecified policy model */
            { double *wb = malloc(sizeof(double) * c); for (int i = 0; i < c; i++) wb[i] = sEb[i].w; qsort(wb, c, sizeof(double), cmp_d); truncb = wb[(int)floor(0.99 * (c - 1))]; free(wb); }
            double truncg = pow(2.0, floor(4.0 * log2(trunc) + 1e-9) / 4.0);   /* largest 2^(j/4) <= trunc */
            if (diag) fprintf(diag, "%d,%d,%d,%.6g,%.6g\n", rep, K, c, trunc, truncg);
            { double a1 = 0; int gotA = 0, gotB = 0;
              for (int i = 0; i < c; i++) { a1 += wv[i].w;
                  if (!gotB && a1 >= (1 - BETA_B) * sW) { capB = wv[i].v; gotB = 1; }
                  if (!gotA && a1 >= (1 - BETA_A) * sW) { capA = wv[i].v; gotA = 1; } } }
            q[IPW] = wq(sE, cumE, c, 0.0, 1 - ALPHA);
            q[IPW_BADPI] = wq(sEb, cumEb, c, 0.0, 1 - ALPHA);
            q[WCP_CAPA] = wq(sE, cumE, c, capA, 1 - ALPHA + BETA_A);
            q[WCP_CAPB] = wq(sE, cumE, c, capB, 1 - ALPHA + BETA_B);
            /* grid estimators of theta(r) */
            double thg[G], thd[G], thtr[G], tht[G], thdt[G];
            for (int j = 0; j < G; j++) thg[j] = thd[j] = thtr[j] = tht[j] = thdt[j] = 0;
            for (int j = 0; j < G && !SKIP_ICE; j++) {
                double sg = 0, sdr = 0, st = 0, sdt = 0;
                for (int i = 0; i < n; i++) {
                    Unit *u = &ca[i];
                    feat_mu(u, f); double m0 = sigm(lin(P_MU, f, bq[j][0]));
                    Q0[i] = m0; sg += m0;
                    double term = m0, tt = m0, mk = m0;
                    { double tt2 = m0, mk2 = m0;
                      for (int k = 0; k < K; k++) {
                        if (k >= u->absk) break;
                        double W = Wt[(size_t)i * KMAX + k]; if (W == 0) break;
                        double nx;
                        if (k == K - 1 || k + 1 >= u->absk) nx = u->R <= rg[j];
                        else { feat_q(u, k + 1, f); nx = sigm(lin(P_Q, f, bq[j][k + 1])); }
                        tt2 += W * (nx - mk2); mk2 = nx;
                      }
                      sdt += tt2; }
                    for (int k = 0; k < K; k++) {
                        if (k >= u->absk) break;
                        double W = Wc[(size_t)i * KMAX + k]; if (W == 0) break;
                        double nx;
                        if (k == K - 1 || k + 1 >= u->absk) nx = u->R <= rg[j];
                        else { feat_q(u, k + 1, f); nx = sigm(lin(P_Q, f, bq[j][k + 1])); }
                        term += W * (nx - mk);
                        tt += (W > trunc ? trunc : W) * (nx - mk);
                        mk = nx;
                    }
                    sdr += term; st += tt;
                }
                thg[j] = sg / n; thd[j] = sdr / n; thtr[j] = st / n; thdt[j] = sdt / n;
                /* sequential targeting (backwards); Qn holds the targeted Q_{k+1} */
                for (int k = K - 1; k >= 0; k--) {
                    double eps = 0;
                    for (int it = 0; it < 30; it++) {
                        double g1 = 0, h1 = 0;
                        for (int i = 0; i < n; i++) {
                            Unit *u = &ca[i];
                            if (k >= u->absk) continue;
                            double w = Wc[(size_t)i * KMAX + k]; if (w == 0) continue;
                            featQ(u, k, f);
                            double pr = sigm(logit_(sigm(lin(k == 0 ? P_MU : P_Q, f, bq[j][k]))) + eps);
                            double y = (k == K - 1 || k + 1 >= u->absk) ? (double)(u->R <= rg[j]) : Qn[i];
                            g1 += w * (y - pr); h1 += w * pr * (1 - pr);
                        }
                        if (h1 < 1e-12) break;
                        double dd = g1 / h1; if (dd > 2) dd = 2; if (dd < -2) dd = -2; eps += dd;
                        if (fabs(dd) < 1e-9) break;
                    }
                    for (int i = 0; i < n; i++) {
                        Unit *u = &ca[i];
                        if (k > 0 && Wc[(size_t)i * KMAX + k - 1] == 0) continue;   /* H_k must be on the target path */
                        if (k >= u->absk) { Qn[i] = u->R <= rg[j]; continue; }
                        featQ(u, k, f);
                        Qn[i] = sigm(logit_(sigm(lin(k == 0 ? P_MU : P_Q, f, bq[j][k]))) + eps);
                    }
                }
                double sq = 0; for (int i = 0; i < n; i++) sq += Qn[i];
                tht[j] = sq / n;
            }
            /* parametric g-formula Q_k on the calibration split, then g-comp and DR with it */
            double thgs[2][G], thds[2][G], thdst[2][G], thdb[G], thdbt[G], thdsg[2][G], thrt[2][G], sdmax[2] = {0, 0}, thba[3][G];
            const double rootn = sqrt((double)n);
            for (int a3 = 0; a3 < 3; a3++) for (int j = 0; j < G; j++) thba[a3][j] = 0;
            for (int spec = 0; spec < 2; spec++) {
                if (nres[spec] < 20) { for (int j = 0; j < G; j++) { thgs[spec][j] = thds[spec][j] = thdst[spec][j] = thdsg[spec][j] = thrt[spec][j] = 0; if (spec) thdb[j] = thdbt[j] = 0; } continue; }
                for (int i = 0; i < n; i++) {
                    Unit *u = &ca[i];
                    for (int k = 0; k < K; k++) {
                        if (k >= u->absk) break;
                        if (k > 0 && Wc[(size_t)i * KMAX + k - 1] == 0) break;
                        if (spec == 0) sim_Q(u, k, K, btr[0], res[0], nres[0], 0, rg, Qs[0] + ((size_t)i * KMAX + k) * G);
                        else sim_Qh(u, k, K, btr[1], res[1], nres[1], rg, Qs[1] + ((size_t)i * KMAX + k) * G);
                    }
                }
                for (int j = 0; j < G; j++) {
                    double sg = 0, sdr = 0, st = 0, sdb = 0, sdbt = 0, stg = 0, srt = 0, st2 = 0;
                    for (int i = 0; i < n; i++) {
                        Unit *u = &ca[i];
                        double m0 = Qs[spec][(size_t)i * KMAX * G + j];
                        sg += m0;
                        double term = m0, tt = m0, tb = m0, tbt = m0, ttg = m0, trt = m0, mk = m0;
                        for (int k = 0; k < K; k++) {
                            if (k >= u->absk) break;
                            double W = Wc[(size_t)i * KMAX + k]; if (W == 0) break;
                            double nx = (k == K - 1 || k + 1 >= u->absk) ? (double)(u->R <= rg[j]) : Qs[spec][((size_t)i * KMAX + k + 1) * G + j];
                            term += W * (nx - mk); tt += (W > trunc ? trunc : W) * (nx - mk); { double wb_ = Wb[(size_t)i * KMAX + k]; tb += wb_ * (nx - mk); tbt += (wb_ > truncb ? truncb : wb_) * (nx - mk); }
                            ttg += (W > truncg ? truncg : W) * (nx - mk); trt += (W > rootn ? rootn : W) * (nx - mk); mk = nx;
                        }
                        sdr += term; st += tt; sdb += tb; sdbt += tbt; stg += ttg; srt += trt; st2 += tt * tt;
                    }
                    thgs[spec][j] = sg / n; thds[spec][j] = sdr / n; thdst[spec][j] = st / n; thdsg[spec][j] = stg / n; thrt[spec][j] = srt / n;
                    { double v = st2 / n - (st / n) * (st / n); double sdv = sqrt(v > 0 ? v * n / (n - 1.0) : 0); if (sdv > sdmax[spec]) sdmax[spec] = sdv; }
                    if (spec) { thdb[j] = sdb / n; thdbt[j] = sdbt / n; }
                }
                { const char *nm3[3] = {"sim", "hist", "hist_badpi"};
                  for (int w3 = spec; w3 <= 2 * spec; w3++) {   /* spec 0: sim with Wc; spec 1: hist with Wc and with Wb */
                    double Ls, cs_, ss; int fe;
                    if (SKIP_BA) continue;
                    bound_aware(n, K, ca, w3 == 2 ? Wb : Wc, Qs[spec], rg, thba[w3], &Ls, &cs_, &ss, &fe);
                    if (bao) { fprintf(bao, "%d,%d,%d,%s,%.6g,%.6g,%.6g,%d,%.6g\n", rep, K, n, nm3[w3], Ls, cs_, ss, fe, trunc); fflush(bao); }
                  } }
            }
            if (sdo) { fprintf(sdo, "%d,%d,%d,%d,%.6g,%.6g,%.6g\n", rep, K, n, G, trunc, sdmax[0], sdmax[1]); fflush(sdo); }
            q[GCOMP_SIM] = cross(rg, thgs[0], 1 - ALPHA, &flag[GCOMP_SIM]);
            q[DR_SIM] = cross(rg, thds[0], 1 - ALPHA, &flag[DR_SIM]);
            q[DR_SIM_TRUNC] = cross(rg, thdst[0], 1 - ALPHA, &flag[DR_SIM_TRUNC]);
            q[GCOMP_HIST] = cross(rg, thgs[1], 1 - ALPHA, &flag[GCOMP_HIST]);
            q[DR_HIST] = cross(rg, thds[1], 1 - ALPHA, &flag[DR_HIST]);
            q[DR_HIST_TRUNC] = cross(rg, thdst[1], 1 - ALPHA, &flag[DR_HIST_TRUNC]);
            q[DR_HIST_BADPI] = cross(rg, thdb, 1 - ALPHA, &flag[DR_HIST_BADPI]);
            q[DR_HIST_BADPI_TRUNC] = cross(rg, thdbt, 1 - ALPHA, &flag[DR_HIST_BADPI_TRUNC]);
            q[DR_SIM_TRUNC_G] = cross(rg, thdsg[0], 1 - ALPHA, &flag[DR_SIM_TRUNC_G]);
            q[DR_HIST_TRUNC_G] = cross(rg, thdsg[1], 1 - ALPHA, &flag[DR_HIST_TRUNC_G]);
            q[DR_SIM_ALG1] = alg1(rg, thdsg[0], 1 - ALPHA, &flag[DR_SIM_ALG1]);      /* level rounded down to 2^(j/4) */
            q[DR_HIST_ALG1] = alg1(rg, thdsg[1], 1 - ALPHA, &flag[DR_HIST_ALG1]);
            q[GCOMP_SIM_ALG1] = alg1(rg, thgs[0], 1 - ALPHA, &flag[GCOMP_SIM_ALG1]);
            q[DR_SIM_ROOT] = alg1(rg, thrt[0], 1 - ALPHA, &flag[DR_SIM_ROOT]);
            q[DR_SIM_INF_ALG1] = alg1(rg, thds[0], 1 - ALPHA, &flag[DR_SIM_INF_ALG1]);
            q[GCOMP_HIST_ALG1] = alg1(rg, thgs[1], 1 - ALPHA, &flag[GCOMP_HIST_ALG1]);
            q[DR_HIST_ROOT] = alg1(rg, thrt[1], 1 - ALPHA, &flag[DR_HIST_ROOT]);
            q[DR_HIST_INF_ALG1] = alg1(rg, thds[1], 1 - ALPHA, &flag[DR_HIST_INF_ALG1]);
            q[DR_SIM_TRUNC_B] = cross(rg, thba[0], 1 - ALPHA, &flag[DR_SIM_TRUNC_B]);
            q[DR_HIST_TRUNC_B] = cross(rg, thba[1], 1 - ALPHA, &flag[DR_HIST_TRUNC_B]);
            q[DR_HIST_BADPI_TRUNC_B] = cross(rg, thba[2], 1 - ALPHA, &flag[DR_HIST_BADPI_TRUNC_B]);
            q[GCOMP] = cross(rg, thg, 1 - ALPHA, &flag[GCOMP]);
            q[DR] = cross(rg, thd, 1 - ALPHA, &flag[DR]);
            q[DR_TRUNC] = cross(rg, thtr, 1 - ALPHA, &flag[DR_TRUNC]);
            q[TMLE] = cross(rg, tht, 1 - ALPHA, &flag[TMLE]);
            q[DR_TRUEPI] = cross(rg, thdt, 1 - ALPHA, &flag[DR_TRUEPI]);
            /* ---- test units: counterfactual outcomes under the target sequence ---- */
            for (int t = 0; t < NT; t++) tRs[t] = te[t].Rcf;
            qsort(tRs, NT, sizeof(double), cmp_d);
            q[ORACLE] = tRs[(int)ceil((1 - ALPHA) * NT) - 1];
            if (rso) {
                double sbar = 0; for (int t = 0; t < NT; t++) sbar += te[t].s; sbar /= NT;
                const double *Wall[3] = {Wc, Wt, Wb}; double mx[3] = {0, 0, 0}, tq[3];
                for (int i = 0; i < n; i++) {
                    Unit *u = &tr[i]; double W[3] = {1, 1, 1}; int on = 1;
                    feat_mu(u, f); u->mu = lin(P_MU, f, bmu);     /* the main loop sets mu for the other three samples only */
                    for (int k = 0; k < K; k++) {
                        if (k < u->absk && on) {
                            if ((u->ac[k] | (u->ar[k] << 1)) == TGT[k]) { W[0] /= PIHAT(u, k); W[1] /= pi_of(u->pcs[k], u->prs[k], TGT[k]); W[2] /= PIHATB(u, k); }
                            else { on = 0; W[0] = W[1] = W[2] = 0; }
                        }
                        for (int j = 0; j < 3; j++) { Wtr[j][(size_t)i * KMAX + k] = W[j]; if (W[j] > mx[j]) mx[j] = W[j]; }
                    }
                    /* largest weight over the training, nuisance and calibration samples */
                    u = &nu[i]; W[0] = W[1] = W[2] = 1;
                    for (int k = 0; k < K && k < u->absk && (u->ac[k] | (u->ar[k] << 1)) == TGT[k]; k++) {
                        W[0] /= PIHAT(u, k); W[1] /= pi_of(u->pcs[k], u->prs[k], TGT[k]); W[2] /= PIHATB(u, k);
                        for (int j = 0; j < 3; j++) if (W[j] > mx[j]) mx[j] = W[j];
                    }
                    for (int j = 0; j < 3; j++) for (int k = 0; k < K; k++) if (Wall[j][(size_t)i * KMAX + k] > mx[j]) mx[j] = Wall[j][(size_t)i * KMAX + k];
                }
                for (int j = 0; j < 3; j++) {   /* 0.99 quantile of the calibration followers' weights, as for the truncated estimator */
                    int m = 0; for (int i = 0; i < n; i++) if (ca[i].M) Qn[m++] = Wall[j][(size_t)i * KMAX + K - 1];
                    qsort(Qn, m, sizeof(double), cmp_d); tq[j] = Qn[(int)floor(0.99 * (m - 1))];
                }
                uint64_t keep = mc_s; mc_s = sd * 7000003ULL + (uint64_t)rep * 257ULL + (uint64_t)K;   /* own random numbers */
                for (int spec = 0; spec < 2; spec++) if (nres[spec] >= 20)
                    for (int i = 0; i < n; i++)
                        for (int k = 0; k < K; k++) {
                            Unit *u = &tr[i];
                            if (k >= u->absk || (k > 0 && Wtr[0][(size_t)i * KMAX + k - 1] == 0)) break;
                            if (spec == 0) sim_Q(u, k, K, btr[0], res[0], nres[0], 0, rg, Qtr[0] + ((size_t)i * KMAX + k) * G);
                            else sim_Qh(u, k, K, btr[1], res[1], nres[1], rg, Qtr[1] + ((size_t)i * KMAX + k) * G);
                        }
                mc_s = keep;
                static const char *MN[2] = {"sim", "hist"}, *WN[3] = {"est", "true", "badpi"};
                for (int spec = 0; spec < 2; spec++) for (int j = 0; j < 3; j++) {
                    if (nres[spec] < 20 || (spec == 0 && j > 0)) continue;
                    for (int v = 0; v < 3; v++) {        /* 0: RSP (first root, untruncated); 1: RSCP; 2: RSCP with truncated weights */
                        if (v == 0 && j == 1) continue;
                        double L = v == 2 ? tq[j] : HUGE_VAL, B = v == 2 ? tq[j] : mx[j], s0 = NAN, gs0 = NAN, qa; int fg = 0;
                        if (v == 0) { qa = first_root(rg, j == 2 ? thdb : thds[spec], 1 - ALPHA); B = NAN; if (qa == HUGE_VAL) fg = 2; }
                        else qa = rscp(n, K, tr, Wtr[j], Qtr[spec], ca, Wall[j], Qs[spec], rg, L, B, &s0, &gs0, &fg, wv);
                        int cnt = 0; while (cnt < NT && tRs[cnt] <= qa) cnt++;
                        fprintf(rso, "%d,%d,%d,%s,%s,%s,%.6g,%.6g,%.6g,%.5f,%.6g,%.5f,%.5f,%d,%d,%.2f,%.2f\n", rep, K, n, MN[spec], WN[j],
                                v == 0 ? "rsp" : v == 1 ? "rscp" : "rscp_trunc", L, B, s0, gs0, qa, (double)cnt / NT, qa == HUGE_VAL ? NAN : 2 * qa * sbar, fg, mc, ess, esst);
                    }
                }
                fflush(rso);
            }
            double cov[NM] = {0}, wsum[NM] = {0}; int ninf[NM] = {0};
            for (int t = 0; t < NT; t++) {
                Unit *u = &te[t];
                feat_mu(u, f);
                for (int a = 0; a < NM; a++) {
                    double qa = q[a];
                    if (a == BASEW) qa = wq(sB, cumB, c, 1 / fmax(sigm(lin(P_MU, f, be)), 1e-6), 1 - ALPHA);
                    if (a == WCP_ORACLE) qa = wq(sT, cumT, c, u->wcf, 1 - ALPHA);
                    if (qa == HUGE_VAL) { ninf[a]++; cov[a] += 1; } else { cov[a] += u->Rcf <= qa; wsum[a] += 2 * qa * u->s; }
                }
            }
            if (raw) {
                for (int a = 0; a < NM; a++) if (!skipped(a))
                    fprintf(raw, "%d,%.2f,%d,%d,%d,%s,%.3f,%d,%.3f,%s,%d,%d,%llu,%d,%d,%s,%.5f,%.5f,%.5f,%d,%d,%.2f,%.2f,%.5f,%.4f,%.5f\n", POL_MODE, GAMMA, WIN, INCL, T0, tg, C0, SCORE, NOISE_SD,
                            MU == 2 ? mlab : "ols", n, NT, (unsigned long long)sd, rep, K, NAME[a], cov[a] / NT, NT - ninf[a] > 0 ? wsum[a] / (NT - ninf[a]) : NAN,
                            (double)ninf[a] / NT, flag[a], mc, ess, esst, tmx / tW, sdlr, rm);
                fflush(raw);
            }
            for (int a = 0; a < NM; a++) {
                double cv = cov[a] / NT; cs[K][a] += cv; cs2[K][a] += cv * cv;
                covr[((size_t)K * NM + a) * reps + used[K]] = cv;
                if (NT - ninf[a] > 0) { ws[K][a] += wsum[a] / (NT - ninf[a]); wn[K][a] += 1; }
                fl[K][a] += (a == NAIVE || a == BASEW || a == IPW || a == IPW_BADPI || a == WCP_ORACLE || a == WCP_CAPA || a == WCP_CAPB) ? (double)ninf[a] / NT : flag[a];
            }
            msum[K] += mc; esum[K] += ess; etsum[K] += esst; mxsum[K] += tmx / tW; lrsum[K] += sdlr; rmsum[K] += rm; used[K]++;
        }
        fprintf(stderr, "rep %d done (%.0f s)\n", rep, difftime(time(NULL), t_start));
        if (diag) fflush(diag);
    }
    if (MU == 1 || MU == 3) return 0;
    printf("policy,gamma,win,incl,t0,target,c0,score,noise,mu_model,n,n_test,K,method,coverage_mean,coverage_sd,coverage_p05,width_mean_cm,frac_inf_or_flag,"
           "followers_cal,ess_est,ess_true,maxw_share_true,sd_log_ratio,mu_rmse_cf,reps_used\n");
    double *tmp = malloc(sizeof(double) * (reps > 0 ? reps : 1));
    for (int K = 1; K <= KM; K++)
        for (int a = 0; a < NM; a++) {
            if (skipped(a)) continue;
            int u = used[K];
            double mean = u ? cs[K][a] / u : NAN, sdv = u ? sqrt(fmax(0, cs2[K][a] / u - mean * mean)) : NAN, p05 = NAN;
            if (u) { memcpy(tmp, covr + ((size_t)K * NM + a) * reps, sizeof(double) * u); qsort(tmp, u, sizeof(double), cmp_dd); p05 = tmp[(int)floor(0.05 * (u - 1))]; }
            printf("%d,%.2f,%d,%d,%d,%s,%.3f,%d,%.3f,%s,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%.1f,%.1f,%.1f,%.4f,%.3f,%.4f,%d\n", POL_MODE, GAMMA, WIN, INCL, T0, tg, C0, SCORE, NOISE_SD,
                   MU == 2 ? mlab : "ols", n, NT, K, NAME[a], mean, sdv, p05,
                   wn[K][a] > 0 ? ws[K][a] / wn[K][a] : NAN, u ? fl[K][a] / u : NAN, u ? msum[K] / u : NAN, u ? esum[K] / u : NAN, u ? etsum[K] / u : NAN,
                   u ? mxsum[K] / u : NAN, u ? lrsum[K] / u : NAN, u ? rmsum[K] / u : NAN, u);
        }
    fflush(stdout);
    if (OLS_FALLBACK) fprintf(stderr, "OLS fallbacks: %ld\n", OLS_FALLBACK);
    return 0;
}
