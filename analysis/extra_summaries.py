# Recomputes the summaries of the additional experiments (results/extra/*/summary) from the per-repetition results in
# results/extra/x1/x1_raw.csv.gz and results/extra/x2/x2_raw.csv.gz, with the code of extra/aggregate.py, into OUT,
# and reports whether they agree with the stored ones.
import os, shutil, subprocess, sys, tempfile
import pandas as pd
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
tmp = tempfile.mkdtemp()
out = os.path.join(tmp, 'out')
for part, files in (('x1', ['x1_raw']), ('x2', ['x2_raw', 'x2_sd', 'x2_ba'])):
    for f in files:
        d = pd.read_csv(f'{R}/results/extra/{part}/{f}.csv.gz')
        sub = {'x1_raw': 'x1/raw', 'x2_raw': 'x2/raw', 'x2_sd': 'x2/sd', 'x2_ba': 'x2/ba'}[f]
        os.makedirs(f'{out}/{sub}', exist_ok=True)
        for name, g in d.groupby('file'):
            g.drop(columns='file').to_csv(f'{out}/{sub}/{name}.csv', index=False)
subprocess.run([sys.executable, f'{R}/extra/aggregate.py'], env=dict(os.environ, EXTRA_OUT=out), check=True,
               stdout=subprocess.DEVNULL)
ok = True
for part, names in (('x1', ['x1_summary', 'x1_models', 'x1_sel5_choice']),
                    ('x2', ['x2_summary', 'x2_sampling', 'x2_boundaware', 'x2_minimal_n'])):
    for nm in names:
        a = pd.read_csv(f'{out}/summary/{nm}.csv'); b = pd.read_csv(f'{R}/results/extra/{part}/summary/{nm}.csv')
        num = [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c])]
        same = a.shape == b.shape and list(a.columns) == list(b.columns) and all(
            ((a[c] - b[c]).abs().fillna(0) < 1e-9).all() if c in num else (a[c].astype(str) == b[c].astype(str)).all()
            for c in a.columns)
        ok &= same
        print(nm, 'identical' if same else 'DIFFERENT')
if '--write' in sys.argv:   # replaces the stored summaries of the sample-size experiment
    for nm in ('x2_sampling', 'x2_minimal_n'):
        shutil.copy(f'{out}/summary/{nm}.csv', f'{R}/results/extra/x2/summary/{nm}.csv')
shutil.rmtree(tmp)
print('all identical' if ok else 'differences found')
