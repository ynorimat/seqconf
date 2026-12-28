import sys, importlib.util, numpy as np
sys.path.insert(0, sys.argv[1])           # stubs for tqdm / seaborn / matplotlib
spec = importlib.util.spec_from_file_location("cs", sys.argv[2])
cs = importlib.util.module_from_spec(spec); spec.loader.exec_module(cs)
n, gamma = int(sys.argv[3]), float(sys.argv[4]); T = 30
np.random.seed(12345)
p = cs.generate_params(n, gamma, gamma, 15, 0)
o = cs.simulate_factual(p, T)
V = o['cancer_volume']; L = o['sequence_lengths'].astype(int); dfl = o['death_flags'].sum(1) > 0; rfl = o['recovery_flags'].sum(1) > 0
br = dfl | rfl
print("t,alive,dead,recovered,diam_mean,diam_sd,diam_q10,diam_q50,diam_q90,chemo_rate,radio_rate")
for t in [1, 5, 10, 20, 29]:
    absb = br & (L <= t)
    alive = ~absb
    d = cs.calc_diameter(V[alive, t])
    print("%d,%.4f,%.4f,%.4f,%.3f,%.3f,%.3f,%.3f,%.3f,%.4f,%.4f" % (t, alive.mean(), (absb & dfl).mean(), (absb & rfl).mean(), d.mean(), d.std(),
          np.quantile(d, 0.1), np.quantile(d, 0.5), np.quantile(d, 0.9), o['chemo_application'][alive, t].mean(), o['radio_application'][alive, t].mean()))
