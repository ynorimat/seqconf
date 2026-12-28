"""Aggregates the outputs of runner.py, checks the pre-specified criteria and writes the zip to bring back.

    python aggregate.py            (run by runner.py at the end; can be run again by hand)

Writes out/summary/*.csv, out/summary/report.md and results_extra_<time>.zip next to this file.
"""
import datetime as dt
import glob
import gzip
import io
import math
import os
import platform
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('EXTRA_OUT', os.path.join(HERE, 'out'))
SUM = os.path.join(OUT, 'summary')
os.makedirs(SUM, exist_ok=True)
REPORT = []
MODELS = ['h1', 'tr', 'tr2', 'r12nx', 'gbm']
FAM = {'gcomp': 'gcomp_{}', 'dr_trunc': 'dr_{}_trunc', 'dr_trunc_b': 'dr_{}_trunc_b', 'dr': 'dr_{}'}


def say(s=''):
    print(s)
    REPORT.append(s)


def read_chunks(pattern):
    fs = sorted(glob.glob(pattern))
    if not fs:
        return None
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def cov_table(d, keys):
    d = d.copy()
    d['coverage'] = pd.to_numeric(d['coverage'], errors='coerce')
    d['width_cm'] = pd.to_numeric(d['width_cm'], errors='coerce')
    g = d.groupby(keys)
    t = g.agg(reps=('rep', 'nunique'), cov=('coverage', 'mean'), cov_sd=('coverage', 'std'),
              width=('width_cm', 'mean'), frac_inf=('frac_inf', 'mean'),
              flag1=('flag', lambda x: int((x == 1).sum())), flag2=('flag', lambda x: int((x == 2).sum()))).reset_index()
    t['cov_se'] = t['cov_sd'] / np.sqrt(t['reps'])
    return t.drop(columns='cov_sd')


INTCOLS = ('K', 'n', 'reps')


def md(df, floatfmt=3):
    cols = list(df.columns)
    lines = ['| ' + ' | '.join(map(str, cols)) + ' |', '|' + '---|' * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)) and c not in INTCOLS:
                cells.append(f'{v:.{floatfmt}f}')
            elif isinstance(v, (float, np.floating)):
                cells.append(f'{int(v)}' if np.isfinite(v) else 'nan')
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def x2_name(path):
    """'A_none_n5000_r010.csv' -> ('A_none', 5000)"""
    b = os.path.basename(path)[:-4]
    b = b.rsplit('_r', 1)[0]
    s, n = b.rsplit('_n', 1)
    return s, int(n)


# =================================================================================================== X1
def x1():
    d = read_chunks(os.path.join(OUT, 'x1', 'raw', '*.csv'))
    if d is None:
        say('X1: no output'); return
    d['setting'] = d['target'] + '_g' + d['gamma'].map(lambda g: f'{g:g}') + '_t' + d['t0'].astype(str)
    pri = d['t0'] == 18
    d['set_name'] = np.where(pri, 'CF_', 'PN_') + d['target'] + '_g' + d['gamma'].map(lambda g: f'{g:g}')
    t = cov_table(d[~d.method.str.startswith(('ba_', 'crps_', 'sel', 'sd_level', 'trunc_level'))],
                  ['set_name', 'K', 'method'])
    t.to_csv(os.path.join(SUM, 'x1_summary.csv'), index=False)
    say('## X1: outcome-model multiverse (ICU)')
    say(f'rows {len(d)}, settings {d.set_name.nunique()}, repetitions per setting '
        f'{d.groupby("set_name").rep.nunique().to_dict()}')
    rows = []
    for (s, K), g in t.groupby(['set_name', 'K']):
        cv = dict(zip(g.method, g['cov']))
        for fam, pat in FAM.items():
            vals = {m: cv.get(pat.format(m), np.nan) for m in MODELS}
            v = np.array(list(vals.values()))
            sel5 = cv.get(pat.format('sel5'), np.nan)
            rows.append(dict(setting=s, K=K, family=fam, **{m: vals[m] for m in MODELS}, sel5=sel5,
                             worst=np.nanmin(v), spread=np.nanmax(v) - np.nanmin(v),
                             worst_dev=np.nanmax(np.abs(v - 0.9))))
    mt = pd.DataFrame(rows)
    mt.to_csv(os.path.join(SUM, 'x1_models.csv'), index=False)
    # criteria on the primary (confirmation) settings
    p = mt[mt.setting.str.startswith('CF_')]
    gc = p[p.family == 'gcomp'].set_index(['setting', 'K'])
    dr = p[p.family == 'dr_trunc'].set_index(['setting', 'K'])
    cells = gc.index.intersection(dr.index)
    m1_cells = [c for c in cells if c[1] <= 3]
    m1 = all(dr.loc[c, 'worst'] >= 0.885 for c in m1_cells)
    m2n = int(sum(dr.loc[c, 'spread'] < gc.loc[c, 'spread'] for c in cells))
    m3g, m3d = float(np.mean([gc.loc[c, 'worst_dev'] for c in cells])), float(np.mean([dr.loc[c, 'worst_dev'] for c in cells]))
    say(f'cells (primary settings x K): {len(cells)}')
    say(f'M1 (DR worst coverage >= 0.885 at K = 1-3, all {len(m1_cells)} cells): {"MET" if m1 else "NOT MET"}; '
        f'smallest DR worst coverage at K<=3 = {min(dr.loc[c, "worst"] for c in m1_cells):.3f}')
    say(f'M2 (DR spread < g-comp spread in >= 16 of {len(cells)} cells): {"MET" if m2n >= 16 else "NOT MET"} ({m2n} cells)')
    say(f'M3 (mean worst deviation, DR < g-comp): {"MET" if m3d < m3g else "NOT MET"} (DR {m3d:.4f}, g-comp {m3g:.4f})')
    with open(os.path.join(SUM, 'x1_criteria.txt'), 'w') as fh:
        fh.write('\n'.join(REPORT[-4:]) + '\n')
    say()
    for fam in ('gcomp', 'dr_trunc', 'dr_trunc_b'):
        say(f'### {fam}: mean coverage by outcome model (all settings)')
        say(md(mt[mt.family == fam].drop(columns='family')))
        say()
    # model chosen by the CRPS rule
    ch = d[d.method == 'sel5_choice'].copy()
    ch['model'] = ch['coverage'].astype(float).astype(int).map(dict(enumerate(['tr', 'tr2', 'h1', 'r12nx', 'gbm'])))
    ch = ch[ch.K == 1].groupby(['set_name', 'model']).size().unstack(fill_value=0)
    ch.to_csv(os.path.join(SUM, 'x1_sel5_choice.csv'))
    say('### model chosen by the CRPS rule (repetitions)')
    say(md(ch.reset_index()))
    say()
    # agreement with the published confirmation run (repetitions 0-49, original methods)
    lines = []
    for f in sorted(glob.glob(os.path.join(HERE, 'refs', 'icu_confirm', '*.csv'))):
        nm = os.path.basename(f)[:-4]
        r = pd.read_csv(f)
        x = d[d.set_name == nm]
        m = x.merge(r, on=['rep', 'K', 'method'], suffixes=('', '_r'))
        diff = np.nanmax(np.abs(pd.to_numeric(m.coverage) - pd.to_numeric(m.coverage_r))) if len(m) else np.nan
        lines.append(f'{nm}: published rows {len(r)}, matched {len(m)}, max |coverage difference| {diff:.2e}')
    say('### agreement with the published confirmation run (original methods)')
    for s in lines:
        say('- ' + s)
    say()


# =================================================================================================== X2
def terms(K, L, sd, n, G):
    c = max(1.0, 2 * L - 1)   # c_L = max(1, 2L - 1), the range of the estimating function (28 December 2026; before: 1 + 2KL)
    l = math.log(G)
    H = c * math.sqrt(l / (2 * n))
    Bt = sd * math.sqrt(2 * l / n) + c * l / (3 * n)
    return H, Bt, min(H, Bt)


def x2():
    d = read_chunks(os.path.join(OUT, 'x2', 'raw', '*.csv'))
    if d is None:
        say('X2: no output'); return
    say('## X2: sample size and the bound (tumour)')
    parts = []
    for f in sorted(glob.glob(os.path.join(OUT, 'x2', 'raw', '*.csv'))):
        x = pd.read_csv(f)
        x['setting'] = x2_name(f)[0]
        parts.append(x)
    d = pd.concat(parts, ignore_index=True)
    t = cov_table(d, ['setting', 'n', 'K', 'method'])
    t.to_csv(os.path.join(SUM, 'x2_summary.csv'), index=False)
    say(f'rows {len(d)}; settings {sorted(d.setting.unique())}; n {sorted(d.n.unique())}')
    key = ['gcomp_sim', 'dr_sim_trunc', 'dr_sim_trunc_b', 'gcomp_hist', 'dr_hist_trunc', 'dr_hist_trunc_b', 'ipw', 'baseW',
           'wcp_oracle']
    for s in sorted(t.setting.unique()):
        say(f'### {s}: coverage at K = 5 (rows: n)')
        x = t[(t.setting == s) & (t.K == 5) & t.method.isin(key)].pivot(index='n', columns='method', values='cov')
        say(md(x[[k for k in key if k in x.columns]].reset_index()))
        say()
    # sampling terms at the default level
    sd = []
    for f in sorted(glob.glob(os.path.join(OUT, 'x2', 'sd', '*.csv'))):
        x = pd.read_csv(f); x['setting'] = x2_name(f)[0]; sd.append(x)
    if sd:
        sd = pd.concat(sd, ignore_index=True)
        out = []
        for (s, n, K), g in sd.groupby(['setting', 'n', 'K']):
            v = [terms(K, r.trunc, r.sd_max_hist, n, r.G_finite + 1) for r in g.itertuples()]
            sv = np.array([u[2] for u in v])
            out.append(dict(setting=s, n=n, K=K, reps=len(g), L=g.trunc.median(), sd=g.sd_max_hist.median(),
                            H=np.median([u[0] for u in v]), B=np.median([u[1] for u in v]), s=np.median(sv),
                            share_le_005=float(np.mean(sv <= 0.05))))
        st = pd.DataFrame(out)
        st.to_csv(os.path.join(SUM, 'x2_sampling.csv'), index=False)
        say('### sampling term at the default level (medians over repetitions)')
        say(md(st))
        say()
        mn = []
        for (s, K), g in st.groupby(['setting', 'K']):
            ok = g[g.s <= 0.05]
            mn.append(dict(setting=s, K=K, smallest_n_with_median_s_le_005=int(ok.n.min()) if len(ok) else -1))
        mn = pd.DataFrame(mn)
        mn.to_csv(os.path.join(SUM, 'x2_minimal_n.csv'), index=False)
        say('### smallest n with median sampling term <= 0.05 (-1: none in the range)')
        say(md(mn))
        say()
    ba = []
    for f in sorted(glob.glob(os.path.join(OUT, 'x2', 'ba', '*.csv'))):
        x = pd.read_csv(f); x['setting'] = x2_name(f)[0]; ba.append(x)
    if ba:
        ba = pd.concat(ba, ignore_index=True)
        bt = ba.groupby(['setting', 'n', 'K', 'which']).agg(reps=('rep', 'nunique'), L_hat=('L_hat', 'median'),
                                                          c_hat=('c_hat', 'median'), feasible=('feasible', 'mean'),
                                                          trunc_q99=('trunc_q99', 'median')).reset_index()
        bt.to_csv(os.path.join(SUM, 'x2_boundaware.csv'), index=False)
        say('### bound-aware level (medians), hist and sim models')
        say(md(bt[bt.which.isin(['hist', 'sim'])]))
        say()
    # agreement: Windows build against Linux build, and the rerun points against the published runs
    say('### agreement checks')
    ck = os.path.join(OUT, 'check', 'tumour_check_raw.csv')
    rf = os.path.join(HERE, 'refs', 'tumour', 'check_E1_A_none_r01_linux.csv')
    if os.path.exists(ck) and os.path.exists(rf):
        a, r = pd.read_csv(ck), pd.read_csv(rf)
        m = a.merge(r, on=['rep', 'K', 'method'], suffixes=('', '_r'))
        say(f'- this build ({platform.system()}) vs Linux build (2 repetitions): rows {len(a)} / {len(r)}, matched {len(m)}, '
            f'max |coverage difference| {np.nanmax(np.abs(m.coverage - m.coverage_r)):.2e}, '
            f'max |width difference| {np.nanmax(np.abs(m.width_cm - m.width_cm_r)):.2e}')
    for nm, ref in (('A_none_n5000', 'E1_A_none'), ('A_radio1_n5000', 'E1_A_radio1'), ('B_none_n10000', 'E1_B_none'),
                    ('B_radio1_n10000', 'E1_B_radio1')):
        rp = os.path.join(HERE, 'refs', 'tumour', ref + '.csv')
        s_, n_ = nm.rsplit('_n', 1)
        x = d[(d.setting == s_) & (d.n == int(n_))]
        if os.path.exists(rp) and len(x):
            r = pd.read_csv(rp)
            m = x.merge(r, on=['rep', 'K', 'method'], suffixes=('', '_r'))
            dif = np.abs(m.coverage - m.coverage_r)
            say(f'- {nm} vs published {ref}: matched rows {len(m)}, max |coverage difference| {dif.max():.2e}, '
                f'rows differing by more than 1e-4: {int((dif > 1e-4).sum())}')
    say()


def versions():
    v = [f'python {platform.python_version()}', f'platform {platform.platform()}', f'cpu_count {os.cpu_count()}']
    for mod in ('numpy', 'scipy', 'sklearn', 'pandas'):
        try:
            v.append(f'{mod} {__import__(mod).__version__}')
        except Exception as e:
            v.append(f'{mod} not available ({e})')
    return v


def make_zip():
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M')
    tag = '' if os.path.basename(OUT) == 'out' else os.path.basename(OUT) + '_'
    zp = os.path.join(os.path.dirname(os.path.abspath(OUT)), f'{tag}results_extra_{stamp}.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in glob.glob(os.path.join(SUM, '*')):
            z.write(f, os.path.join('summary', os.path.basename(f)))
        z.write(os.path.join(OUT, 'progress.log'), 'progress.log') if os.path.exists(os.path.join(OUT, 'progress.log')) else None
        for f in glob.glob(os.path.join(OUT, 'check', '*.csv')):
            z.write(f, os.path.join('check', os.path.basename(f)))
        # error logs of the jobs (only the last lines)
        buf = io.StringIO()
        for f in sorted(glob.glob(os.path.join(OUT, 'log', '*.log'))):
            with open(f, encoding='utf-8', errors='replace') as fh:
                tail = fh.readlines()[-2:]
            buf.write(f'== {os.path.basename(f)}\n' + ''.join(tail))
        z.writestr('job_log_tails.txt', buf.getvalue())
        # per-repetition results, concatenated and compressed, if they fit
        raw_parts = {'x1_raw': 'x1/raw', 'x2_raw': 'x2/raw', 'x2_sd': 'x2/sd', 'x2_ba': 'x2/ba'}
        for nm, sub in raw_parts.items():
            fs = sorted(glob.glob(os.path.join(OUT, sub, '*.csv')))
            if not fs:
                continue
            frames = []
            for f in fs:
                x = pd.read_csv(f); x.insert(0, 'file', os.path.basename(f)[:-4]); frames.append(x)
            data = pd.concat(frames, ignore_index=True).to_csv(index=False).encode()
            z.writestr(f'raw/{nm}.csv.gz', gzip.compress(data, 9), compress_type=zipfile.ZIP_STORED)
    size = os.path.getsize(zp) / 2 ** 20
    if size > 45:   # too large to bring back: keep the summaries only
        zs = zp.replace('.zip', '_summary_only.zip')
        with zipfile.ZipFile(zp) as zi, zipfile.ZipFile(zs, 'w', zipfile.ZIP_DEFLATED) as zo:
            for it in zi.infolist():
                if not it.filename.startswith('raw/'):
                    zo.writestr(it, zi.read(it.filename))
        print(f'{zp}: {size:.1f} MB (too large); wrote {zs} ({os.path.getsize(zs) / 2 ** 20:.1f} MB) without raw/')
        return zs
    print(f'wrote {zp} ({size:.1f} MB)')
    return zp


def main():
    say(f'# Additional experiments (prespec_extra_20261219.md), aggregated {dt.datetime.now():%Y-%m-%d %H:%M}')
    say()
    for s in versions():
        say('- ' + s)
    say()
    x1()
    x2()
    with open(os.path.join(SUM, 'report.md'), 'w', encoding='utf-8') as fh:
        fh.write('\n'.join(REPORT) + '\n')
    make_zip()


if __name__ == '__main__':
    main()
