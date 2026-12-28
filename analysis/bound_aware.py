# Table 14. Bound-aware truncation level: reproduction check, coverage/width comparison, chosen levels, and the share of
# repetitions in which the estimate never reaches the level (flag 2; Algorithm 1 would return the whole line).
import csv, glob, os, math, statistics as st, collections
def load(fn): return list(csv.DictReader(open(fn)))
def mean_se(v): m = sum(v) / len(v); return m, (math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) if len(v) > 1 else float('nan'))
out, repro, flags = [], [], []
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')   # results folder of this package
for fn in sorted(glob.glob(f'{R}/tumour/bound_aware/raw/*.csv')):
    nm = os.path.basename(fn)[:-4]
    new = load(fn)
    old = {(r['rep'], r['K'], r['method']): r for r in load(f'{R}/tumour/raw/{nm}.csv')}
    nc = nd = 0
    for r in new:
        k = (r['rep'], r['K'], r['method'])
        if k in old:
            nc += 1
            if any(r[c] != old[k][c] for c in ['coverage', 'width_cm', 'frac_inf']) or (r['flag'] != '0') != (old[k]['flag'] != '0'): nd += 1
    repro.append(('tumour', nm, nc, nd))
    ba = load(f'{R}/tumour/bound_aware/ba/{nm}.csv')
    by = collections.defaultdict(dict)
    for r in new: by[r['K']].setdefault(r['method'], []).append(r)
    for K in sorted(by, key=int):
        rowd = dict(src='tumour', setting=nm, K=K)
        for m in ['gcomp_hist', 'dr_hist_trunc', 'dr_hist_trunc_b', 'gcomp_sim', 'dr_sim', 'dr_sim_trunc', 'dr_sim_trunc_b', 'ipw_badpi', 'dr_hist_badpi', 'dr_hist_badpi_trunc_b']:
            rs = by[K].get(m, [])
            if not rs: continue
            cv = [float(r['coverage']) for r in rs]; m_, se = mean_se(cv)
            w = [float(r['width_cm']) for r in rs if r['width_cm'] not in ('nan', '')]
            rowd[m] = round(m_, 7); rowd[m + '_se'] = round(se, 7); rowd[m + '_w'] = round(sum(w) / len(w), 4) if w else ''
            f2 = sum(r['flag'] == '2' for r in rs); rowd[m + '_flag2'] = f2
            if m == 'dr_hist_trunc':
                rowd['dr_hist_trunc_alg1'] = round(sum(1.0 if r['flag'] == '2' else float(r['coverage']) for r in rs) / len(rs), 4)
        for which in ['sim', 'hist', 'hist_badpi']:
            b = [r for r in ba if r['K'] == K and r['which'] == which]
            if b:
                rowd[f'L_{which}'] = round(st.median(float(r['L_hat']) for r in b), 3)
                rowd[f'feas_{which}'] = round(sum(int(r['feasible']) for r in b) / len(b), 3)
                rowd['L_q99'] = round(st.median(float(r['trunc_q99']) for r in b), 2)
        out.append(rowd)
for fn in sorted(glob.glob(f'{R}/icu/bound_aware/*.csv')):
    nm = os.path.basename(fn)[:-4]; new = load(fn)
    old = {(r['rep'], r['K'], r['method']): r for r in load(f'{R}/icu/confirm/{nm}.csv')}
    nc = nd = 0
    for r in new:
        k = (r['rep'], r['K'], r['method'])
        if k in old:
            nc += 1
            if any(r[c] != old[k][c] for c in ['coverage', 'width_cm', 'frac_inf']) or (float(r['flag']) != 0) != (float(old[k]['flag']) != 0): nd += 1
    repro.append(('pn_confirm', nm, nc, nd))
    by = collections.defaultdict(dict)
    for r in new: by[r['K']].setdefault(r['method'], []).append(r)
    for K in sorted(by, key=int):
        rowd = dict(src='pn_confirm', setting=nm, K=K)
        for m in ['gcomp_sel', 'dr_sel_trunc', 'dr_sel_trunc_b', 'gcomp_tr', 'dr_tr', 'dr_tr_trunc', 'dr_tr_trunc_b', 'ipw_badpi', 'dr_tr2_badpi', 'dr_tr2_badpi_trunc_b']:
            rs = by[K].get(m, [])
            if not rs: continue
            cv = [float(r['coverage']) for r in rs]; m_, se = mean_se(cv)
            w = [float(r['width_cm']) for r in rs if r['width_cm'] not in ('nan', '')]
            rowd[m] = round(m_, 7); rowd[m + '_se'] = round(se, 7); rowd[m + '_w'] = round(sum(w) / len(w), 4) if w else ''
            rowd[m + '_flag2'] = sum(float(r['flag']) == 2 for r in rs)
        for nm_ in ['dr_sel_trunc_b', 'dr_tr_trunc_b', 'dr_tr2_badpi_trunc_b']:
            b = by[K].get('ba_' + nm_, [])
            if b:
                rowd['L_' + nm_] = round(st.median(float(r['coverage']) for r in b), 3)
                rowd['feas_' + nm_] = round(sum(float(r['frac_inf']) for r in b) / len(b), 3)
        tl = by[K].get('trunc_level', [])
        if tl: rowd['L_q99'] = round(st.median(float(r['coverage']) for r in tl), 2)
        out.append(rowd)
keys = []
for r in out:
    for k in r:
        if k not in keys: keys.append(k)
w = csv.DictWriter(open(f'{R}/derived/bound_aware_results.csv', 'w', newline=''), fieldnames=keys); w.writeheader(); w.writerows(out)
print('reproduction (source, setting, common rows, differing rows):')
for r in repro: print(' ', r)
