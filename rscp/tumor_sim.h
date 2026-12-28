/*
 * tumor_sim.h -- C port of the tumour-growth simulator used by Lim et al. (2018), Bica et al. (2020)
 * and Melnychuk et al. (2022) (file src/data/cancer_sim/cancer_simulation.py of the Causal Transformer
 * repository, commit c49a24f), based on the PK-PD model of Geng et al. (2017).
 *
 * Ported pieces: get_standard_params / generate_params (patient parameters) and simulate_factual
 * (dynamics, behaviour policy, death and recovery).  The behaviour policy always reads the patient's OWN
 * volume history (as simulate_factual does).  The counterfactual test simulators of the repository are
 * NOT ported: counterfactual outcomes are produced here by re-running the same patient with the same
 * random draws (common random numbers) and the target treatments forced.
 *
 * Policy window: incl = 0 reproduces simulate_factual (mean diameter over V[t-win .. t-1], lag 0);
 *                incl = 1 uses V[t-win+1 .. t] (includes the volume measured at the decision time).
 */
#ifndef TUMOR_SIM_H
#define TUMOR_SIM_H
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- RNG: xoshiro256** seeded through splitmix64 ---------------- */
static uint64_t rs_[4];
static inline uint64_t rotl_(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
static inline uint64_t nextu(void) {
    uint64_t r = rotl_(rs_[1] * 5, 7) * 9, t = rs_[1] << 17;
    rs_[2] ^= rs_[0]; rs_[3] ^= rs_[1]; rs_[1] ^= rs_[2]; rs_[0] ^= rs_[3]; rs_[2] ^= t; rs_[3] = rotl_(rs_[3], 45);
    return r;
}
static void seed_rng(uint64_t x) {
    for (int i = 0; i < 4; i++) { x += 0x9e3779b97f4a7c15ULL; uint64_t z = x; z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL; z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL; rs_[i] = z ^ (z >> 31); }
}
static inline double unif(void) { return (nextu() >> 11) * (1.0 / 9007199254740992.0); }
static double gauss(void) {
    double u, v, s;
    do { u = 2 * unif() - 1; v = 2 * unif() - 1; s = u * u + v * v; } while (s >= 1 || s == 0);
    return u * sqrt(-2 * log(s) / s);
}
static inline double sigm(double z) { if (z > 40) z = 40; if (z < -40) z = -40; return 1 / (1 + exp(-z)); }

/* ---------------- constants (as in cancer_simulation.py) ---------------- */
#define PI_ 3.14159265358979323846
static inline double calc_volume(double d) { return 4.0 / 3.0 * PI_ * pow(d / 2.0, 3); }
static inline double calc_diam(double v) { return v <= 0 ? 0.0 : 2.0 * cbrt(v / (4.0 / 3.0 * PI_)); }
#define CELL_DENSITY 5.8e8
#define DMAX 13.0
#define TMAX 96
static double DEATH_VOL, KCAP;
static double NOISE_SD = 0.01;      /* per-day multiplicative noise sd (repository value 0.01; its comment says 5%) */
static double POL_C0 = DMAX / 2.0;
static int POL_MODE = 0;  /* 0: repository policy on mean diameter; 1 (variant): growth-triggered, p = sigmoid(gamma * (log(V_t / V_{t-1}) - POL_C0)) */   /* sigmoid centre of the behaviour policy (repository default D_MAX / 2) */
static void sim_init(void) { DEATH_VOL = calc_volume(13.0); KCAP = calc_volume(30.0); }

typedef struct { double v0, alpha, beta, beta_c, rho; int type, stage; } Patient;
typedef struct { Patient P; double eps[TMAX], urec[TMAX], uc[TMAX], ur[TMAX]; } Draws;

static void draw_patient(Patient *p) {
    static const double obs[5] = {1432, 128, 1306, 7248, 12840};           /* I, II, IIIA, IIIB, IV */
    static const double mu[5] = {1.72, 1.96, 1.91, 2.76, 3.86}, sg[5] = {4.70, 1.63, 9.40, 6.87, 8.82};
    static const double ub[5] = {5.0, 13.0, 13.0, 13.0, 13.0};
    double u = unif() * (1432 + 128 + 1306 + 7248 + 12840), c = obs[0]; int st = 0;
    while (u >= c && st < 4) { st++; c += obs[st]; }
    double lo = (log(0.3) - mu[st]) / sg[st], hi = (log(ub[st]) - mu[st]) / sg[st], z;
    do z = gauss(); while (z < lo || z > hi);                          /* truncated normal by rejection */
    p->stage = st; p->v0 = calc_volume(exp(z * sg[st] + mu[st]));
    const double ma = 0.0398, sa = 0.168, mr = 7e-5, sr = 7.23e-3, rc = 0.87;
    double a, r;
    do { double z1 = gauss(), z2 = gauss(); a = ma + sa * z1; r = mr + sr * (rc * z1 + sqrt(1 - rc * rc) * z2); } while (!(a > 0 && r > 0));
    int type = 1 + (int)(unif() * 3); if (type > 3) type = 3;
    p->type = type;
    p->alpha = a + ma * (type == 1 ? 0.1 : 0.0);
    p->rho = r;
    p->beta = p->alpha / 10.0;
    double zc; do zc = gauss(); while (zc < (0.0 - 0.028) / 0.0007);
    p->beta_c = 0.028 + 0.0007 * zc + 0.028 * (type == 3 ? 0.1 : 0.0);
}
static void draw_all(Draws *D, int T) {
    draw_patient(&D->P);
    for (int t = 0; t < T; t++) { D->eps[t] = NOISE_SD * gauss(); D->urec[t] = unif(); D->uc[t] = unif(); D->ur[t] = unif(); }
}

typedef struct {
    double V[TMAX], Cd[TMAX], Rd[TMAX], pc[TMAX], pr[TMAX], ms[TMAX];
    unsigned char ac[TMAX], ar[TMAX];
    int abs_t;      /* first time of death or recovery, -1 if none */
    int abs_kind;   /* 1 death, 2 recovery */
} Path;

/* Simulate times 0..tend.  Decisions at t >= 1 follow the behaviour policy, except at
 * t in [tf, tf + nf) where action code forced[t - tf] is applied (bit 0 = chemo, bit 1 = radio).
 * Policy probabilities pc/pr are recorded at every decision time, forced or not. */
static void simulate(const Draws *D, Path *P, int tend, int tf, int nf, const int *forced, double gamma, int win, int incl) {
    const Patient *pt = &D->P;
    const double b = gamma / DMAX, c0 = POL_C0;
    P->abs_t = -1; P->abs_kind = 0;
    P->V[0] = pt->v0; P->Cd[0] = 0; P->Rd[0] = 0; P->ac[0] = P->ar[0] = 0; P->pc[0] = P->pr[0] = 0; P->ms[0] = 0;
    for (int t = 1; t <= tend; t++) {
        double Vp = P->V[t - 1];
        double V = Vp * (1 + pt->rho * log(KCAP / Vp) - pt->beta_c * P->Cd[t - 1]
                         - (pt->alpha * P->Rd[t - 1] + pt->beta * P->Rd[t - 1] * P->Rd[t - 1]) + D->eps[t]);
        P->V[t] = V;
        double md, pr, pc;
        if (POL_MODE == 1) {
            md = (V > 0 && Vp > 0) ? log(V / Vp) : 0.0;
            pr = pc = sigm(gamma * (md - c0));
        } else {
            int s0 = incl ? t - win + 1 : t - win, s1 = incl ? t : t - 1;
            if (s0 < 0) s0 = 0;
            md = 0; for (int s = s0; s <= s1; s++) md += calc_diam(P->V[s]); md /= (s1 - s0 + 1);
            pr = sigm(b * (md - c0)); pc = sigm(b * (md - c0));
        }
        P->ms[t] = md;
        P->pc[t] = pc; P->pr[t] = pr;
        int ac, ar;
        if (forced && t >= tf && t < tf + nf) { ac = forced[t - tf] & 1; ar = (forced[t - tf] >> 1) & 1; }
        else { ac = D->uc[t] < pc; ar = D->ur[t] < pr; }
        P->ac[t] = (unsigned char)ac; P->ar[t] = (unsigned char)ar;
        P->Rd[t] = ar ? 2.0 : 0.0;
        P->Cd[t] = P->Cd[t - 1] * 0.5 + (ac ? 5.0 : 0.0);
        int kind = 0;
        if (P->V[t] > DEATH_VOL) { P->V[t] = DEATH_VOL; kind = 1; }
        else if (D->urec[t] < exp(-P->V[t] * CELL_DENSITY)) { P->V[t] = 0; kind = 2; }
        if (kind) {
            P->abs_t = t; P->abs_kind = kind;
            for (int s = t + 1; s <= tend; s++) { P->V[s] = P->V[t]; P->Cd[s] = 0; P->Rd[s] = 0; P->ac[s] = P->ar[s] = 0; P->pc[s] = P->pr[s] = 0; P->ms[s] = 0; }
            return;
        }
    }
}
#endif
