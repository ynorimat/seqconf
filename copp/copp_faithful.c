/*
 * Faithful replication of the multi-stage COPP pipeline as implemented in the authors' code
 * (github.com/callmespring/COPP, commit 5c6da4f, SDM-Figure3/conformalCI_SDM.R, method "Sweight", B = 1),
 * used to check that the coverage gap predicted by Proposition 1 appears under their own choices.
 *
 * DGP (genY_SDM): X_1 = 0.5 N(0,1);  A_t ~ Bernoulli(sigmoid(B0 + B1 X_t));  X_{t+1} = 0.5 X_t + G A_t + 0.5 N(0,1);
 *                 Y = X_H (the state at stage H; the H-th action does not move Y but enters the matching).
 * Target policy: D_t ~ Bernoulli(sigmoid(E0 + E1 X_t)), or "always treat" (DET = 1). Test data are drawn under it.
 *
 * Pipeline (as in the R code):
 *   - n = 2000 trajectories, trainprop 0.75 (1500 training / 500 calibration)
 *   - pi_b per stage: logistic regression of A_t on (1, X_t) on the training part
 *   - pseudo actions A~_t ~ Bernoulli(pi_a), pi_a = pi_e (1 - pi_b) / (pi_e (1 - pi_b) + pi_b (1 - pi_e)); O = all stages match
 *   - e(X_1) = P(O = 1 | X_1): logistic regression on (1, X_1) on the training part
 *   - quantile model of Y on X_1 on selected training units (here OLS location model + residual 5% / 95% quantiles;
 *     the R code uses quantile regression forests), CQR score max(q_lo - Y, Y - q_hi)
 *   - weights 1/e(X_1) on selected calibration units and on the test point, divided by their mean over calibration and
 *     test points, clipped to [0.05, 20]; cutoff = weighted quantile at level min(1, (1 + w_test / sum w)(1 - alpha))
 * Reference methods: copp_e_oracle (X_1-only weights with e(X_1) fitted on 200,000 trajectories, no clipping, true pi_b)
 * and path_oracle (exact path weights prod_t c_t(X_t) on the selected units and the test point's own path weight).
 *
 * Build: gcc -O3 -march=native -o copp_faithful copp_faithful.c -lm
 * Run  : ./copp_faithful reps B0 B1 E0 E1 G DET [n]
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>

#define ALPHA 0.10
#define KMAX 8
static double B0 = -0.5, B1 = 1.0, E0 = -0.5, E1 = 0.5, G_ = 0.1; static int DET = 0;

static uint64_t s[4];
static inline uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nextu(void) { uint64_t r = rotl(s[1] * 5, 7) * 9, t = s[1] << 17; s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t; s[3] = rotl(s[3], 45); return r; }
static void seed(uint64_t x) { for (int i = 0; i < 4; i++) { x += 0x9e3779b97f4a7c15ULL; uint64_t z = x; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; s[i] = z ^ (z >> 31); } }
static inline double unif(void) { return (nextu() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) { double u, v, r; do { u = 2 * unif() - 1; v = 2 * unif() - 1; r = u * u + v * v; } while (r >= 1 || r == 0); return u * sqrt(-2 * log(r) / r); }
static inline double sigm(double z) { if (z > 30) z = 30; if (z < -30) z = -30; return 1 / (1 + exp(-z)); }
static inline double pib(double x) { return sigm(B0 + B1 * x); }
static inline double pie(double x) { return DET ? 1.0 : sigm(E0 + E1 * x); }
static inline double pia_of(double e, double b) { double a = e * (1 - b), c = b * (1 - e); return a + c > 0 ? a / (a + c) : 0.5; }
static inline double cfun(double x) { double b = pib(x), e = pie(x); return e / b + (1 - e) / (1 - b); }

typedef struct { double x[KMAX + 1]; int a[KMAX + 1]; double y, cw; } Traj;
static void gen(Traj *u, int n, int H, int target) {
    for (int i = 0; i < n; i++) {
        double x = 0.5 * gauss(), cw = 1;
        for (int t = 1; t <= H; t++) {
            u[i].x[t] = x;
            int a = target ? unif() < pie(x) : unif() < pib(x);
            u[i].a[t] = a; cw *= cfun(x);
            x = 0.5 * x + G_ * a + 0.5 * gauss();
        }
        u[i].y = u[i].x[H]; u[i].cw = cw;
    }
}
/* logistic regression on (1, z) by Newton */
static void logit1(int n, const double *z, const int *y, double *b) {
    b[0] = 0; b[1] = 0;
    for (int it = 0; it < 50; it++) {
        double g0 = 0, g1 = 0, h00 = 1e-8, h01 = 0, h11 = 1e-8;
        for (int i = 0; i < n; i++) { double p = sigm(b[0] + b[1] * z[i]), w = p * (1 - p), r = y[i] - p; g0 += r; g1 += r * z[i]; h00 += w; h01 += w * z[i]; h11 += w * z[i] * z[i]; }
        double det = h00 * h11 - h01 * h01; if (det <= 0) break;
        double d0 = (h11 * g0 - h01 * g1) / det, d1 = (h00 * g1 - h01 * g0) / det;
        b[0] += d0; b[1] += d1; if (fabs(d0) + fabs(d1) < 1e-9) break;
    }
}
/* cubic logistic for the large-sample e(X_1) */
static void logit3(int n, const double *z, const int *y, double *b) {
    for (int j = 0; j < 4; j++) b[j] = 0;
    for (int it = 0; it < 50; it++) {
        double H[16] = {0}, g[4] = {0};
        for (int i = 0; i < n; i++) { double f[4] = {1, z[i], z[i] * z[i], z[i] * z[i] * z[i]}, eta = 0; for (int j = 0; j < 4; j++) eta += f[j] * b[j];
            double p = sigm(eta), w = p * (1 - p), r = y[i] - p; if (w < 1e-9) w = 1e-9;
            for (int j = 0; j < 4; j++) { g[j] += f[j] * r; for (int l = 0; l < 4; l++) H[j * 4 + l] += w * f[j] * f[l]; } }
        for (int j = 0; j < 4; j++) H[j * 4 + j] += 1e-6;
        /* Gaussian elimination */
        double A[4][5]; for (int j = 0; j < 4; j++) { for (int l = 0; l < 4; l++) A[j][l] = H[j * 4 + l]; A[j][4] = g[j]; }
        for (int c = 0; c < 4; c++) { int pv = c; for (int r = c + 1; r < 4; r++) if (fabs(A[r][c]) > fabs(A[pv][c])) pv = r;
            for (int l = 0; l < 5; l++) { double t = A[c][l]; A[c][l] = A[pv][l]; A[pv][l] = t; }
            for (int r = 0; r < 4; r++) if (r != c) { double f = A[r][c] / A[c][c]; for (int l = c; l < 5; l++) A[r][l] -= f * A[c][l]; } }
        double mx = 0; for (int j = 0; j < 4; j++) { double d = A[j][4] / A[j][j]; b[j] += d; if (fabs(d) > mx) mx = fabs(d); }
        if (mx < 1e-9) break;
    }
}
static inline double e3(const double *b, double z) { return sigm(b[0] + b[1] * z + b[2] * z * z + b[3] * z * z * z); }

typedef struct { double v, w; } SW;
static int cmp_sw(const void *a, const void *b) { double x = ((const SW *)a)->v, y = ((const SW *)b)->v; return (x > y) - (x < y); }
static int cmp_d(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }
/* weighted quantile of scores (weights already sum to 1) at level qt: first index with cumulative weight >= qt */
static double wcut(const SW *sw, const double *cum, int c, double qt) {
    if (qt >= cum[c - 1]) return sw[c - 1].v;
    int lo = 0, hi = c - 1; while (lo < hi) { int mid = (lo + hi) / 2; if (cum[mid] >= qt) hi = mid; else lo = mid + 1; }
    return sw[lo].v;
}
static double wq_inf(const SW *sw, const double *cum, int c, double t, double level) {   /* mass t at +infinity */
    double thr = level * (cum[c - 1] + t);
    if (cum[c - 1] < thr) return HUGE_VAL;
    int lo = 0, hi = c - 1; while (lo < hi) { int mid = (lo + hi) / 2; if (cum[mid] >= thr) hi = mid; else lo = mid + 1; }
    return sw[lo].v;
}

int main(int argc, char **argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 1000;
    if (argc > 2) B0 = atof(argv[2]);
    if (argc > 3) B1 = atof(argv[3]);
    if (argc > 4) E0 = atof(argv[4]);
    if (argc > 5) E1 = atof(argv[5]);
    if (argc > 6) G_ = atof(argv[6]);
    if (argc > 7) DET = atoi(argv[7]);
    int n = argc > 8 ? atoi(argv[8]) : 2000, ntr = (int)(0.75 * n), NT = 10000, NE = 200000;
    Traj *d = malloc(sizeof(Traj) * n), *te = malloc(sizeof(Traj) * NT), *big = malloc(sizeof(Traj) * NE);
    double *z = malloc(sizeof(double) * (NE > n ? NE : n)), *res = malloc(sizeof(double) * n), *cumF = malloc(sizeof(double) * n), *cumE = malloc(sizeof(double) * n), *cumP = malloc(sizeof(double) * n);
    int *yy = malloc(sizeof(int) * (NE > n ? NE : n)), *O = malloc(sizeof(int) * n);
    SW *sF = malloc(sizeof(SW) * n), *sE = malloc(sizeof(SW) * n), *sP = malloc(sizeof(SW) * n);
    double *wtest = malloc(sizeof(double) * NT);
    seed(20261218ULL);
    printf("B0,B1,E0,E1,G,DET,n,H,method,coverage_mean,coverage_se,frac_inf,selected_cal_mean,reps_used\n");
    for (int H = 3; H <= 5; H++) {
        /* large-sample e(X_1) with the true pi_b (reference only) */
        gen(big, NE, H, 0);
        for (int i = 0; i < NE; i++) { int o = 1; for (int t = 1; t <= H; t++) { double pa = pia_of(pie(big[i].x[t]), pib(big[i].x[t])); o &= ((unif() < pa) == big[i].a[t]); } z[i] = big[i].x[1]; yy[i] = o; }
        double be3[4]; logit3(NE, z, yy, be3);
        double cs[3] = {0}, cs2[3] = {0}, fi[3] = {0}, sel = 0; int used = 0;
        for (int rep = 0; rep < reps; rep++) {
            gen(d, n, H, 0); gen(te, NT, H, 1);
            /* pi_b per stage on the training part */
            double bb[KMAX + 1][2];
            for (int t = 1; t <= H; t++) { for (int i = 0; i < ntr; i++) { z[i] = d[i].x[t]; yy[i] = d[i].a[t]; } logit1(ntr, z, yy, bb[t]); }
            /* pseudo actions and matching for all n */
            for (int i = 0; i < n; i++) { int o = 1; for (int t = 1; t <= H; t++) { double x = d[i].x[t], pa = pia_of(pie(x), sigm(bb[t][0] + bb[t][1] * x)); o &= ((unif() < pa) == d[i].a[t]); } O[i] = o; }
            /* e(X_1) on the training part, linear logistic */
            double be[2]; for (int i = 0; i < ntr; i++) { z[i] = d[i].x[1]; yy[i] = O[i]; } logit1(ntr, z, yy, be);
            /* quantile model on selected training units */
            double sx = 0, sy = 0, sxx = 0, sxy = 0; int m = 0;
            for (int i = 0; i < ntr; i++) if (O[i]) { double x = d[i].x[1]; sx += x; sy += d[i].y; sxx += x * x; sxy += x * d[i].y; m++; }
            if (m < 20) continue;
            double b1 = (sxy - sx * sy / m) / (sxx - sx * sx / m + 1e-12), b0 = sy / m - b1 * sx / m;
            int r = 0; for (int i = 0; i < ntr; i++) if (O[i]) res[r++] = d[i].y - b0 - b1 * d[i].x[1];
            qsort(res, r, sizeof(double), cmp_d);
            double rlo = res[(int)floor(0.05 * (r - 1))], rhi = res[(int)ceil(0.95 * (r - 1))];
            /* selected calibration units */
            int c = 0; double sumw = 0;
            for (int i = ntr; i < n; i++) if (O[i]) {
                double x = d[i].x[1], mu = b0 + b1 * x, sc = fmax(mu + rlo - d[i].y, d[i].y - mu - rhi);
                sF[c].v = sc; sF[c].w = 1 / sigm(be[0] + be[1] * x); sE[c].v = sc; sE[c].w = 1 / e3(be3, x); sP[c].v = sc; sP[c].w = d[i].cw;
                sumw += sF[c].w; c++;
            }
            if (c < 10) continue;
            /* R code: divide calibration and test weights by their common mean, clip to [0.05, 20] */
            double sumt = 0; for (int t = 0; t < NT; t++) { wtest[t] = 1 / sigm(be[0] + be[1] * te[t].x[1]); sumt += wtest[t]; }
            double avg = (sumw + sumt) / (c + NT);
            for (int i = 0; i < c; i++) { double w = sF[i].w / avg; sF[i].w = w < 0.05 ? 0.05 : (w > 20 ? 20 : w); }
            qsort(sF, c, sizeof(SW), cmp_sw); qsort(sE, c, sizeof(SW), cmp_sw); qsort(sP, c, sizeof(SW), cmp_sw);
            double tot = 0; for (int i = 0; i < c; i++) tot += sF[i].w;
            double a1 = 0, a2 = 0, a3 = 0; for (int i = 0; i < c; i++) { a1 += sF[i].w / tot; cumF[i] = a1; a2 += sE[i].w; cumE[i] = a2; a3 += sP[i].w; cumP[i] = a3; }
            double cov[3] = {0}; int ninf[3] = {0};
            for (int t = 0; t < NT; t++) {
                double x = te[t].x[1], mu = b0 + b1 * x, sc = fmax(mu + rlo - te[t].y, te[t].y - mu - rhi);
                double wt = wtest[t] / avg; wt = wt < 0.05 ? 0.05 : (wt > 20 ? 20 : wt);
                double qt = (1 + wt / tot) * (1 - ALPHA); if (qt > 1) qt = 1;
                double q0 = wcut(sF, cumF, c, qt);
                double q1 = wq_inf(sE, cumE, c, 1 / e3(be3, x), 1 - ALPHA);
                double q2 = wq_inf(sP, cumP, c, te[t].cw, 1 - ALPHA);
                cov[0] += sc <= q0;
                if (q1 == HUGE_VAL) { ninf[1]++; cov[1] += 1; } else cov[1] += sc <= q1;
                if (q2 == HUGE_VAL) { ninf[2]++; cov[2] += 1; } else cov[2] += sc <= q2;
            }
            for (int j = 0; j < 3; j++) { double cv = cov[j] / NT; cs[j] += cv; cs2[j] += cv * cv; fi[j] += (double)ninf[j] / NT; }
            sel += c; used++;
        }
        static const char *NM[3] = {"copp_faithful", "copp_e_oracle", "path_oracle"};
        for (int j = 0; j < 3; j++) {
            double mean = cs[j] / used, sd = sqrt(fmax(0, cs2[j] / used - mean * mean));
            printf("%.2f,%.2f,%.2f,%.2f,%.2f,%d,%d,%d,%s,%.4f,%.4f,%.4f,%.1f,%d\n", B0, B1, E0, E1, G_, DET, n, H, NM[j], mean, sd / sqrt(used), fi[j] / used, sel / used, used);
        }
        fflush(stdout);
    }
    return 0;
}
