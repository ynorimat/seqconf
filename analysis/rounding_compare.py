# Table 12. Compare the unrounded and rounded truncation levels; check that all other rows reproduce the original runs exactly.
import csv, glob, os, math, collections, sys
def rows(fn):
    return list(csv.DictReader(open(fn)))
def stats(v):
    n=len(v); m=sum(v)/n; sd=math.sqrt(sum((x-m)**2 for x in v)/(n-1)) if n>1 else float('nan'); return m, sd/math.sqrt(n)
out=[]; repro=[]
def compare(new_fn, orig_fn, pairs, setting, src):
    new=rows(new_fn); orig={(r['rep'],r['K'],r['method']):r for r in rows(orig_fn)}
    nd=0; nc=0
    for r in new:
        k=(r['rep'],r['K'],r['method'])
        if k in orig:
            nc+=1
            if any(r[c]!=orig[k][c] for c in ['coverage','width_cm','frac_inf','flag']): nd+=1
    repro.append((src, setting, nc, nd))
    by=collections.defaultdict(dict)
    for r in new: by[(r['rep'],r['K'])][r['method']]=r
    Ks=sorted({r['K'] for r in new}, key=int)
    for a,b in pairs:
        for K in Ks:
            ca=[float(by[(rp,K)][a]['coverage']) for (rp,KK) in by if KK==K and a in by[(rp,KK)]]
            cb=[float(by[(rp,K)][b]['coverage']) for (rp,KK) in by if KK==K and b in by[(rp,KK)]]
            wa=[float(by[(rp,K)][a]['width_cm']) for (rp,KK) in by if KK==K and a in by[(rp,KK)] and by[(rp,K)][a]['width_cm'] not in ('nan','')]
            wb=[float(by[(rp,K)][b]['width_cm']) for (rp,KK) in by if KK==K and b in by[(rp,KK)] and by[(rp,K)][b]['width_cm'] not in ('nan','')]
            d=[x-y for x,y in zip(cb,ca)]
            ma,sa=stats(ca); mb,sb=stats(cb)
            out.append(dict(src=src, setting=setting, K=K, base=a, rounded=b, reps=len(ca), cov_base=round(ma,4), cov_round=round(mb,4),
                            mcse_base=round(sa,4), diff_mean=round(sum(d)/len(d),5), diff_maxabs=round(max(abs(x) for x in d),5),
                            width_base=round(sum(wa)/len(wa),4), width_round=round(sum(wb)/len(wb),4)))
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')   # results folder of this package
for fn in sorted(glob.glob(f'{R}/tumour/rounding/raw/*.csv')):
    nm=os.path.basename(fn)[:-4]
    compare(fn, f'{R}/tumour/raw/{nm}.csv', [('dr_hist_trunc','dr_hist_trunc_g'),('dr_sim_trunc','dr_sim_trunc_g')], nm, 'tumour')
for fn in sorted(glob.glob(f'{R}/icu/rounding/explore/*.csv')):
    nm=os.path.basename(fn)[:-4]
    compare(fn, f'{R}/icu/explore/{nm}.csv', [('dr_tr2_trunc','dr_tr2_trunc_g')], nm, 'pn_explore')
for fn in sorted(glob.glob(f'{R}/icu/rounding/confirm/*.csv')):
    nm=os.path.basename(fn)[:-4]
    compare(fn, f'{R}/icu/confirm/{nm}.csv', [('dr_sel_trunc','dr_sel_trunc_g'),('dr_tr2_trunc','dr_tr2_trunc_g')], nm, 'pn_confirm')
w=csv.DictWriter(open(f'{R}/derived/rounding_comparison.csv','w',newline=''), fieldnames=list(out[0].keys())); w.writeheader(); w.writerows(out)
print('reproduction (source, setting, common rows, differing rows):')
for r in repro: print(' ', r)
