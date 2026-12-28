/*
 * ct_trainset.c -- factual training data for the Causal Transformer, from the same simulator and behaviour
 * policy as seqconf_main.c (all patients from day 0, no conditioning on survival; layout of the repository's
 * simulate_factual: arrays are zero after death / recovery, sequence_length = absorption day or L - 1).
 *
 * Build: gcc -O2 -ffp-contract=off -o ct_trainset ct_trainset.c -lm
 * Run  : ./ct_trainset N L gamma win incl c0 noise_sd policy_mode seed out.bin
 * File : int32 header[8] = {0x31545153 ("SQT1"), 1, N, L, 0, 0, 0, 0}, then int8 type[N], int32 seqlen[N],
 *        float32 V[N][L], float32 chemo_conc[N][L], float32 radio_dose[N][L], uint8 chemo[N][L], uint8 radio[N][L]
 */
#include <stdio.h>
#include "tumor_sim.h"

int main(int argc, char **argv) {
    if (argc < 11) { fprintf(stderr, "usage: ct_trainset N L gamma win incl c0 noise_sd policy_mode seed out.bin\n"); return 1; }
    int N = atoi(argv[1]), L = atoi(argv[2]);
    double gamma = atof(argv[3]); int win = atoi(argv[4]), incl = atoi(argv[5]);
    double c0 = atof(argv[6]); NOISE_SD = atof(argv[7]); POL_MODE = atoi(argv[8]);
    uint64_t sd = strtoull(argv[9], NULL, 10);
    if (L < 2 || L > TMAX - 1) { fprintf(stderr, "L out of range\n"); return 1; }
    sim_init(); POL_C0 = c0; seed_rng(sd);
    signed char *ty = malloc(N); int32_t *sl = malloc(4 * (size_t)N);
    float *V = calloc((size_t)N * L, 4), *Cd = calloc((size_t)N * L, 4), *Rd = calloc((size_t)N * L, 4);
    unsigned char *ac = calloc((size_t)N * L, 1), *ar = calloc((size_t)N * L, 1);
    static Draws D; static Path P;
    long ndeath = 0, nrec = 0;
    for (int i = 0; i < N; i++) {
        draw_all(&D, L);
        simulate(&D, &P, L - 1, 0, 0, NULL, gamma, win, incl);
        int end = P.abs_t >= 0 ? P.abs_t : L - 1;
        ndeath += P.abs_kind == 1; nrec += P.abs_kind == 2;
        ty[i] = (signed char)D.P.type; sl[i] = end;
        for (int t = 0; t <= end; t++) {
            size_t ix = (size_t)i * L + t;
            V[ix] = (float)P.V[t]; Cd[ix] = (float)P.Cd[t]; Rd[ix] = (float)P.Rd[t]; ac[ix] = P.ac[t]; ar[ix] = P.ar[t];
        }
    }
    FILE *fp = fopen(argv[10], "wb"); if (!fp) { fprintf(stderr, "cannot write %s\n", argv[10]); return 1; }
    int32_t h[8] = {0x31545153, 1, N, L, 0, 0, 0, 0};
    fwrite(h, 4, 8, fp); fwrite(ty, 1, N, fp); fwrite(sl, 4, N, fp);
    fwrite(V, 4, (size_t)N * L, fp); fwrite(Cd, 4, (size_t)N * L, fp); fwrite(Rd, 4, (size_t)N * L, fp);
    fwrite(ac, 1, (size_t)N * L, fp); fwrite(ar, 1, (size_t)N * L, fp);
    fclose(fp);
    double tc = 0, trd = 0, cnt = 0;
    for (int i = 0; i < N; i++) for (int t = 1; t <= sl[i]; t++) { tc += ac[(size_t)i * L + t]; trd += ar[(size_t)i * L + t]; cnt++; }
    fprintf(stderr, "%s: N=%d L=%d deaths=%.3f recoveries=%.3f chemo_rate=%.3f radio_rate=%.3f\n", argv[10], N, L,
            (double)ndeath / N, (double)nrec / N, tc / cnt, trd / cnt);
    return 0;
}
