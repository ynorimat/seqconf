/* Summary statistics of factual trajectories, for comparison with the Python simulator. */
#include <stdio.h>
#include "tumor_sim.h"
int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 20000; double gamma = argc > 2 ? atof(argv[2]) : 2.0;
    int win = argc > 3 ? atoi(argv[3]) : 15, incl = argc > 4 ? atoi(argv[4]) : 0; int T = 30;
    sim_init(); seed_rng(12345);
    static const int TS[5] = {1, 5, 10, 20, 29};
    double alive[5] = {0}, dead[5] = {0}, rec[5] = {0}, ch[5] = {0}, ra[5] = {0}, sd[5] = {0}, sd2[5] = {0};
    double *dv[5]; for (int j = 0; j < 5; j++) dv[j] = malloc(sizeof(double) * n);
    int nd[5] = {0};
    Draws D; Path P;
    for (int i = 0; i < n; i++) {
        draw_all(&D, T + 1); simulate(&D, &P, T - 1, 0, 0, NULL, gamma, win, incl);
        for (int j = 0; j < 5; j++) {
            int t = TS[j];
            int absb = P.abs_t >= 0 && P.abs_t <= t;
            if (absb) { if (P.abs_kind == 1) dead[j]++; else rec[j]++; continue; }
            alive[j]++; ch[j] += P.ac[t]; ra[j] += P.ar[t];
            double d = calc_diam(P.V[t]); sd[j] += d; sd2[j] += d * d; dv[j][nd[j]++] = d;
        }
    }
    printf("t,alive,dead,recovered,diam_mean,diam_sd,diam_q10,diam_q50,diam_q90,chemo_rate,radio_rate\n");
    for (int j = 0; j < 5; j++) {
        int m = nd[j];
        for (int a = 1; a < m; a++) { double x = dv[j][a]; int b = a - 1; while (b >= 0 && dv[j][b] > x) { dv[j][b + 1] = dv[j][b]; b--; } dv[j][b + 1] = x; }
        double mean = sd[j] / m;
        printf("%d,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f\n", TS[j], alive[j] / n, dead[j] / n, rec[j] / n, mean,
               sqrt(sd2[j] / m - mean * mean), dv[j][(int)(0.1 * m)], dv[j][(int)(0.5 * m)], dv[j][(int)(0.9 * m)], ch[j] / alive[j], ra[j] / alive[j]);
    }
    return 0;
}
