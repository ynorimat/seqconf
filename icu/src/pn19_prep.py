"""
pn19_prep.py -- build the covariate cohort for the semi-synthetic experiment from the PhysioNet/CinC Challenge 2019
training data (training_setA + training_setB, CC BY 4.0), packed into one file by the download step:
    physionet2019_training.psv.gz : header "set|pid|HR|O2Sat|...|SepsisLabel", one row per patient-hour.

Cohort: patients with at least LMAX hourly rows.  Covariates: the first LMAX hours of the listed variables,
carried forward within a patient, remaining gaps (before the first measurement) set to the cohort median,
then standardised with cohort means and standard deviations (clipped to +-5).  Static: age (standardised), sex.

usage: python pn19_prep.py physionet2019_training.psv.gz out.npz [--lmax 19] [--vars ...]
"""
import argparse
import json

import numpy as np
import pandas as pd

DEFAULT_VARS = ('HR,O2Sat,Temp,SBP,MAP,DBP,Resp,BUN,Creatinine,Glucose,Potassium,Hct,Hgb,WBC,Platelets,HCO3,'
                'Chloride,Calcium,Magnesium,Phosphate')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src'); ap.add_argument('out')
    ap.add_argument('--lmax', type=int, default=19)
    ap.add_argument('--vars', default=DEFAULT_VARS)
    a = ap.parse_args()
    df = pd.read_csv(a.src, sep='|', dtype={'set': str})
    df['key'] = df['set'] + df['pid'].astype(str).str.zfill(6)
    stats = {'rows': int(len(df)), 'patients': int(df['key'].nunique())}
    g = df.groupby('key', sort=False)
    L = g.size()
    stats['length_quantiles'] = {str(q): float(L.quantile(q)) for q in (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)}
    stats['share_len_ge'] = {str(m): float((L >= m).mean()) for m in (13, 19, 25, 31, 37, 49)}
    iculos_ok = g['ICULOS'].apply(lambda s: bool(np.all(np.diff(s.values) == 1))).mean()
    stats['iculos_consecutive_share'] = float(iculos_ok)
    names = a.vars.split(',')
    first = df.groupby('key', sort=False).head(a.lmax)
    first = first[first['key'].isin(L[L >= a.lmax].index)]
    stats['cohort'] = int(first['key'].nunique())
    stats['missing_share_first_lmax_hours'] = {v: float(first[v].isna().mean()) for v in names}
    stats['ever_measured_share'] = {v: float(first.groupby('key')[v].apply(lambda s: s.notna().any()).mean())
                                    for v in names}
    keys = first['key'].unique()
    N, P = len(keys), len(names)
    vals = first[names].to_numpy(dtype=np.float64).reshape(N, a.lmax, P)
    # carry forward within patient
    for t in range(1, a.lmax):
        m = np.isnan(vals[:, t, :])
        vals[:, t, :][m] = vals[:, t - 1, :][m]
    med = np.nanmedian(vals.reshape(-1, P), axis=0)
    vals = np.where(np.isnan(vals), med[None, None, :], vals)
    mu, sd = vals.reshape(-1, P).mean(0), vals.reshape(-1, P).std(0) + 1e-9
    X = np.clip((vals - mu) / sd, -5, 5).astype(np.float32)
    st = first.groupby('key', sort=False).head(1)
    age = st['Age'].to_numpy(dtype=np.float64)
    S = np.column_stack([(age - age.mean()) / age.std(), st['Gender'].to_numpy(dtype=np.float64)]).astype(np.float32)
    sets = np.array([k[0] for k in keys])
    np.savez_compressed(a.out, X=X, S=S, names=np.array(names), keys=keys.astype(str), sets=sets,
                        raw_mean=mu, raw_sd=sd, raw_median=med)
    stats['sets'] = {s: int((sets == s).sum()) for s in ('A', 'B')}
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
