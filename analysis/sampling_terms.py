# Table 13. Sampling terms of Theorem 2 evaluated at the truncation levels and standard deviations of the actual runs
# (first 20 repetitions; medians over repetitions). |G| counts the finite grid points plus +infinity.
import csv, glob, math, os, statistics as st
rows = []
def terms(K, L, sd, n, G):
    c = max(1.0, 2 * L - 1)   # c_L = max(1, 2L - 1), the range of the estimating function (28 December 2026; before: 1 + 2KL)
    l = math.log(G); H = c * math.sqrt(l / (2 * n)); B = sd * math.sqrt(2 * l / n) + c * l / (3 * n)
    return H, B
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')   # results folder of this package
T = f'{R}/tumour/sd'
lab = {'E1_A_none': 'Tumour, A, none', 'E1_A_radio1': 'Tumour, A, radio first', 'E1_B_none': 'Tumour, B, none', 'E1_B_radio1': 'Tumour, B, radio first'}
for nm in ['E1_A_none', 'E1_A_radio1', 'E1_B_none', 'E1_B_radio1']:
    d = [r for r in csv.DictReader(open(f'{T}/{nm}.csv')) if int(r['rep']) < 20]
    for K in sorted({r['K'] for r in d}, key=int):
        dk = [r for r in d if r['K'] == K]
        Hs, Bs = [], []
        for r in dk:
            H, B = terms(int(K), float(r['trunc']), float(r['sd_max_hist']), int(r['n']), int(r['G_finite']) + 1); Hs.append(H); Bs.append(B)
        rows.append(dict(src='tumour', setting=lab[nm], K=K, reps=len(dk), n=dk[0]['n'], L=st.median(float(r['trunc']) for r in dk),
                         sd=st.median(float(r['sd_max_hist']) for r in dk), H=st.median(Hs), B=st.median(Bs), s=st.median(min(h, b) for h, b in zip(Hs, Bs))))
P = f'{R}/icu/sd'
labp = {'CF_none_g1': 'Intensive care, none, $\\gamma=1$', 'CF_none_g2': 'Intensive care, none, $\\gamma=2$',
        'CF_t1first_g1': 'Intensive care, treatment 1 first, $\\gamma=1$', 'CF_t1first_g2': 'Intensive care, treatment 1 first, $\\gamma=2$'}
for fn in sorted(glob.glob(f'{P}/CF_*.csv')):
    nm = os.path.basename(fn)[:-4]; d = [r for r in csv.DictReader(open(fn)) if int(r['rep']) < 20]
    for K in sorted({r['K'] for r in d}, key=int):
        sdr = {r['rep']: r for r in d if r['K'] == K and r['method'] == 'sd_level'}
        trr = {r['rep']: r for r in d if r['K'] == K and r['method'] == 'trunc_level'}
        Hs, Bs, Ls, Ss = [], [], [], []
        for rp in sdr:
            L = float(trr[rp]['coverage']); sd = float(sdr[rp]['coverage']); G = int(float(sdr[rp]['width_cm'])) + 1; n = int(sdr[rp]['n'])
            H, B = terms(int(K), L, sd, n, G); Hs.append(H); Bs.append(B); Ls.append(L); Ss.append(sd)
        rows.append(dict(src='pn_confirm', setting=labp[nm], K=K, reps=len(sdr), n=n, L=st.median(Ls), sd=st.median(Ss), H=st.median(Hs), B=st.median(Bs),
                         s=st.median(min(h, b) for h, b in zip(Hs, Bs))))
w = csv.DictWriter(open(f'{R}/derived/sampling_terms.csv', 'w', newline=''), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
for r in rows: print(r['src'], r['setting'], r['K'], r['n'], f"L={r['L']:.1f} sd={r['sd']:.2f} H={r['H']:.3f} B={r['B']:.3f} s={r['s']:.3f}")
