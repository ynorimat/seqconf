"""Runs the additional experiments X1 and X2 (prespec_extra_20261219_en.md) on one or several machines, then aggregates them and
writes a small zip to bring back.

    python runner.py [--workers N] [--only x1|x2] [--dry]

Every job writes to a temporary file that is renamed when the job ends without error, so the script can be stopped
and started again: finished jobs are skipped.  Progress goes to out/progress.log.
"""
import argparse
import concurrent.futures as cf
import datetime as dt
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get('EXTRA_OUT', os.path.join(HERE, 'out'))
EXE = os.path.join(HERE, 'bin', 'seqconf_main.exe' if os.name == 'nt' else 'seqconf_main')
PY = sys.executable

# ------------------------------------------------------------------------------------------------ X2: tumour, n
# name, policy args (gamma win incl T0 target KM c0 score seed noise policy_mode), n, seed
A = dict(gamma='10', win='15', incl='0', c0='6.5', noise='0.01', pm='0')
B = dict(gamma='20', win='1', incl='1', c0='0.03', noise='0.03', pm='1')
X2 = []
for tg in ('none', 'radio1'):
    for n, sd in ((5000, 2701), (10000, 2801), (20000, 2802), (40000, 2803), (80000, 2804), (160000, 2805)):
        X2.append((f'A_{tg}_n{n}', A, tg, n, sd))
    for n, sd in ((10000, 2702), (20000, 2811), (40000, 2812), (80000, 2813), (160000, 2814)):
        X2.append((f'B_{tg}_n{n}', B, tg, n, sd))
X2_CHUNK = 10
X2_REPS = 100

# ------------------------------------------------------------------------------------------------ X1: ICU multiverse
CF = ['--cohort', 'icu/cohort_L25.npz', '--t0', '18', '--kmax', '6', '--n', '6000', '--n_test', '8000', '--seed', '21',
      '--dgp_seed', '11', '--f_vars', 'MAP,O2Sat,Creatinine', '--h1_vars', 'Resp,HR,Glucose', '--h2_vars', 'Temp,DBP,Platelets']
PN = ['--cohort', 'icu/cohort_L19.npz', '--h2_vars', 'SBP,Resp,O2Sat']
X1 = [('CF_none_g1', CF, 'none', '1'), ('CF_none_g2', CF, 'none', '2'), ('CF_t1first_g1', CF, 't1first', '1'),
      ('CF_t1first_g2', CF, 't1first', '2'),
      ('PN_none_g05', PN, 'none', '0.5'), ('PN_none_g1', PN, 'none', '1'), ('PN_none_g2', PN, 'none', '2'),
      ('PN_none_g3', PN, 'none', '3'), ('PN_t1first_g1', PN, 't1first', '1'), ('PN_t1first_g2', PN, 't1first', '2')]
X1_CHUNK = 5
X1_REPS = 100


def jobs(only):
    js = []
    # check of the Windows build against the Linux build (policy A, no treatment, n = 5000, repetitions 0-1)
    if only in (None, 'x2'):
        js.append(dict(kind='check', name='check_tumour', cost=60.0,
                       final=os.path.join(OUT, 'check', 'tumour_check_raw.csv'),
                       cmd=[EXE, '100', '5000', A['gamma'], A['win'], A['incl'], '15', 'none', '5', A['c0'], '1', '2701',
                            A['noise'], A['pm'], '10000'],
                       env=dict(REP_START='0', REP_END='2', SKIP_ICE='1')))
        for name, P, tg, n, sd in X2:
            per_rep = (2.4 if P is A else 12.0) * (n / 5000 if P is A else n / 10000) ** 1.44
            for r0 in range(0, X2_REPS, X2_CHUNK):
                r1 = r0 + X2_CHUNK
                base = os.path.join(OUT, 'x2', '{}', f'{name}_r{r0:03d}.csv')
                js.append(dict(kind='x2', name=f'{name}_r{r0:03d}', cost=per_rep * X2_CHUNK, final=base.format('raw'),
                               extra={'SD_OUT': base.format('sd'), 'BA_OUT': base.format('ba')},
                               cmd=[EXE, str(X2_REPS), str(n), P['gamma'], P['win'], P['incl'], '15', tg, '5', P['c0'], '1',
                                    str(sd), P['noise'], P['pm'], '10000'],
                               env=dict(REP_START=str(r0), REP_END=str(r1), SKIP_ICE='1')))
    if only in (None, 'x1'):
        for name, args, tg, g in X1:
            per_rep = 240.0 if tg == 'none' else 150.0
            for r0 in range(0, X1_REPS, X1_CHUNK):
                r1 = r0 + X1_CHUNK
                final = os.path.join(OUT, 'x1', 'raw', f'{name}_r{r0:03d}.csv')
                js.append(dict(kind='x1', name=f'{name}_r{r0:03d}', cost=per_rep * X1_CHUNK, final=final,
                               cmd=[PY, '-X', 'faulthandler', os.path.join(HERE, 'icu', 'pn19_multiverse.py')] + args +
                                   ['--target', tg, '--gamma', g, '--rep_start', str(r0), '--reps', str(r1)],
                               pyout=True))
    return js


LOCK = threading.Lock()


def child_env():
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    if os.name == 'nt':
        pre = sys.prefix
        dirs = [pre, os.path.join(pre, 'Library', 'mingw-w64', 'bin'), os.path.join(pre, 'Library', 'usr', 'bin'),
                os.path.join(pre, 'Library', 'bin'), os.path.join(pre, 'Scripts'), os.path.join(pre, 'bin')]
        env['PATH'] = os.pathsep.join(d for d in dirs if os.path.isdir(d)) + os.pathsep + env.get('PATH', '')
    return env


PROBE = (
    "import numpy as np, scipy.special, sklearn\n"
    "from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier\n"
    "from sklearn.linear_model import LogisticRegression\n"
    "r = np.random.default_rng(0); X = r.normal(size=(3000, 5)); y = X[:, 0] + r.normal(size=3000)\n"
    "np.linalg.solve(X.T @ X + np.eye(5), X.T @ y)\n"
    "HistGradientBoostingRegressor(max_iter=5).fit(X, y).predict(X)\n"
    "HistGradientBoostingClassifier(max_iter=5).fit(X, y > 0).predict_proba(X)\n"
    "LogisticRegression().fit(X, y > 0)\n"
    "print('probe ok', np.__version__, sklearn.__version__)\n")


def preflight(only):
    """stops within seconds if something the requested part needs is missing"""
    probs = []
    if only in (None, 'x2') and not os.path.exists(EXE):
        probs.append(f'missing {EXE}')
    if only in (None, 'x1'):
        # the same libraries and calls as the X1 jobs, in a child process with the same environment
        try:
            pr = subprocess.run([PY, '-X', 'faulthandler', '-c', PROBE], env=child_env(), capture_output=True, text=True,
                                timeout=300)
            if pr.returncode != 0:
                probs.append(f'X1 test of numpy/scipy/scikit-learn failed in {sys.executable} (exit {pr.returncode}, '
                             f'hex {pr.returncode & 0xffffffff:x}): ' + (pr.stderr.strip()[-1500:] or pr.stdout.strip()[-500:]))
        except Exception as e:
            probs.append(f'X1 test could not run: {e}')
    free = shutil.disk_usage(HERE).free / 2 ** 30
    if free < 3:
        probs.append(f'only {free:.1f} GB free on the disk of {HERE}')
    return probs


def fallback_zip(reason):
    """zip with the status, the log tails and the per-repetition outputs, using the standard library only (for runs
    that failed or where pandas is missing); everything else is aggregated on the PC"""
    stamp = dt.datetime.now().strftime('%Y%m%d_%H%M')
    tag = '' if os.path.basename(OUT) == 'out' else os.path.basename(OUT) + '_'
    zp = os.path.join(os.path.dirname(os.path.abspath(OUT)), f'{tag}results_extra_{stamp}_raw.zip')
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        z.writestr('status.txt', f'{reason}\npython {platform.python_version()} ({sys.executable})\n'
                                 f'platform {platform.platform()}\ncpu_count {os.cpu_count()}\n')
        for root, _, files in os.walk(OUT):
            for f in files:
                p = os.path.join(root, f)
                rel = os.path.relpath(p, OUT)
                if f.endswith('.log') and rel.startswith('log'):
                    with open(p, encoding='utf-8', errors='replace') as fh:
                        z.writestr(rel, ''.join(fh.readlines()[-30:]))
                elif f.endswith(('.csv', '.txt', '.md')) or f == 'progress.log':
                    z.write(p, rel)
    size = os.path.getsize(zp) / 2 ** 20
    log(f'wrote {zp} ({size:.1f} MB)' + ('  WARNING: larger than 45 MB' if size > 45 else ''))


def log(msg):
    line = f'{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}'
    with LOCK:
        print(line, flush=True)
        with open(os.path.join(OUT, 'progress.log'), 'a', encoding='utf-8') as fh:
            fh.write(line + '\n')


def run(job):
    final = job['final']
    tmp = final + '.tmp'
    os.makedirs(os.path.dirname(final), exist_ok=True)
    os.makedirs(os.path.join(OUT, 'log'), exist_ok=True)
    env = child_env()
    env.update(job.get('env', {}))
    extra_tmp = {}
    for k, p in job.get('extra', {}).items():
        os.makedirs(os.path.dirname(p), exist_ok=True)
        extra_tmp[k] = p + '.tmp'
        env[k] = extra_tmp[k]
    cmd = list(job['cmd'])
    if job.get('pyout'):
        if os.path.exists(tmp):
            os.remove(tmp)
        cmd += ['--out', tmp]
    else:
        env['RAW_OUT'] = tmp
    t0 = time.time()
    with open(os.path.join(OUT, 'log', job['name'] + '.log'), 'w', encoding='utf-8') as lf, \
            open(os.path.join(OUT, 'log', job['name'] + '.stdout'), 'w', encoding='utf-8') as so:
        rc = subprocess.call(cmd, cwd=HERE, env=env, stdout=so, stderr=lf)
    if rc != 0:
        return job, rc, time.time() - t0
    for k, p in job.get('extra', {}).items():
        os.replace(extra_tmp[k], p)
    os.replace(tmp, final)
    return job, 0, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) // 2 - 2))
    ap.add_argument('--only', choices=['x1', 'x2'])
    ap.add_argument('--dry', action='store_true')
    ap.add_argument('--shard', default='1/1', help='k/n: run the k-th of n disjoint parts of the job list (for several '
                                                    'machines or notebooks writing into the same output folder)')
    ap.add_argument('--quick', action='store_true', help='short test into out_quick (2 tumour chunks of 2 repetitions, '
                                                          'one ICU repetition)')
    a = ap.parse_args()
    global OUT
    if a.quick:
        OUT = os.path.join(HERE, 'out_quick'); os.environ['EXTRA_OUT'] = OUT
    os.makedirs(OUT, exist_ok=True)
    probs = preflight(a.only)
    if probs:
        for p_ in probs:
            log('STOP: ' + p_)
        sys.exit(2)
    js = jobs(a.only)
    if a.quick:
        q = []
        for j in js:
            if j['kind'] == 'check' or j['name'] in ('A_none_n5000_r000', 'B_radio1_n10000_r000'):
                if j['kind'] == 'x2':
                    j['env']['REP_END'] = '2'
                q.append(j)
            elif j['name'] == 'CF_t1first_g2_r000':
                j['cmd'][-1] = '1'
                q.append(j)
        js = q
    # the assignment to shards uses the full, sorted list, so it does not change when the run is restarted
    order = sorted(js, key=lambda j: (j['kind'] != 'check', -j['cost'], j['name']))
    sk, sn = (int(v) for v in a.shard.split('/'))
    mine = [j for i, j in enumerate(order) if i % sn == sk - 1]
    todo = [j for j in mine if not os.path.exists(j['final'])]
    total_cost = sum(j['cost'] for j in todo)
    log(f'shard {a.shard}: {len(mine)} of {len(js)} jobs, {len(todo)} to run, {a.workers} workers, estimated {total_cost / 3600 / a.workers:.1f} h '
        f'(python {platform.python_version()}, {platform.platform()})')
    if a.dry:
        for j in todo[:5]:
            print(j['name'], ' '.join(j['cmd']))
        return
    t_start = time.time(); done_cost = 0.0; failed = []
    with cf.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run, j) for j in todo]
        for k, f in enumerate(cf.as_completed(futs), 1):
            job, rc, sec = f.result()
            done_cost += job['cost']
            el = time.time() - t_start
            eta = el / max(done_cost, 1) * (total_cost - done_cost)
            if rc != 0:
                failed.append(job['name'])
                log(f'FAILED {job["name"]} (exit {rc}, hex {rc & 0xffffffff:x}); see '
                    f'{os.path.join(OUT, "log", job["name"] + ".log")}')
            else:
                log(f'done {k}/{len(todo)} {job["name"]} ({sec / 60:.1f} min); elapsed {el / 3600:.2f} h, '
                    f'remaining about {eta / 3600:.2f} h')
    if failed:
        log(f'{len(failed)} jobs failed: {failed[:10]} ... run the same command again to retry them')
        fallback_zip(f'{len(failed)} jobs failed: {failed}')
        sys.exit(1)
    missing = [j['name'] for j in js if not os.path.exists(j['final'])]
    if missing:
        log(f'this shard is finished; {len(missing)} jobs of other shards are not finished yet, so the aggregation is '
            f'left to the last shard (or run aggregate.py later)')
        sys.exit(0)
    log('all jobs finished; aggregating')
    try:
        import pandas   # noqa: F401
        rc = subprocess.call([PY, os.path.join(HERE, 'aggregate.py')], cwd=HERE)
    except Exception as e:
        log(f'pandas is not available ({e}); the outputs are zipped without aggregation')
        rc = -1
    log(f'aggregate.py exit {rc}')
    if rc != 0:
        fallback_zip(f'aggregation not done (exit {rc}); all jobs finished')
    sys.exit(0 if rc in (0, -1) else rc)


if __name__ == '__main__':
    main()
