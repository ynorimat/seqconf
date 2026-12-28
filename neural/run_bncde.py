"""run_bncde.py -- BNCDE comparison from start to finish: build, simulate, train, predict, calibrate, summarise, zip.
Needs a GPU and the public code of Hess et al. (2024), commit 2f926a0, cloned into neural/Bayesian-Neural-CDE.
python run_bncde.py [--quick] [--parallel N] [--only A,B] [--horizons 1,3,5] [--reps 20] [--work DIR]
Finished steps are skipped and training resumes from the last epoch, so the same command can simply be started again."""
import argparse, datetime, glob, os, shutil, subprocess, sys, time, zipfile
H = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--parallel", type=int, default=0)
ap.add_argument("--only", default="A,B"); ap.add_argument("--horizons", default="1,3,5"); ap.add_argument("--reps", type=int, default=20); ap.add_argument("--work", default="")
a = ap.parse_args()
work = os.path.abspath(a.work or os.path.join(H, "work_quick" if a.quick else "work")); os.makedirs(work, exist_ok=True)
pols, Ks = a.only.split(","), [int(k) for k in a.horizons.split(",")]
reps = 1 if a.quick else a.reps
if a.quick:
    pols, Ks = ["B"], [1]


def say(*x):
    s = f"{datetime.datetime.now():%m-%d %H:%M:%S} " + " ".join(map(str, x)); print(s, flush=True); open(os.path.join(work, "progress.log"), "a", encoding="utf-8").write(s + "\n")


def sh(cmd, env=None, **k):
    r = subprocess.run(cmd, env=dict(os.environ, **(env or {})), capture_output=True, text=True, **k)
    if r.returncode:
        say("FAILED", cmd, r.stdout[-1500:], r.stderr[-3000:]); sys.exit(1)
    return r


import torch
ng = torch.cuda.device_count(); say("torch", torch.__version__, "GPUs", ng, [torch.cuda.get_device_name(i) for i in range(ng)])
if ng == 0 and not a.quick:
    say("No GPU is visible to PyTorch. Training would take days on a CPU; stopping."); sys.exit(1)
if shutil.disk_usage(work).free < 3e9:
    say("Less than 3 GB free on the disk; stopping."); sys.exit(1)
par = a.parallel or max(1, 3 * ng)
# 1. the simulator (same program as the paper's tumour runs, with an option that writes the trajectories)
exe = os.path.join(work, "seqconf_main_v8" + (".exe" if os.name == "nt" else ""))
if not os.path.exists(exe):
    cc = [shutil.which("gcc")] if shutil.which("gcc") else [sys.executable, "-m", "ziglang", "cc"]
    sh(cc + ["-O2", "-ffp-contract=off", "-w", "-o", exe, os.path.join(H, "seqconf_main_v8.c")] + ([] if os.name == "nt" else ["-lm"])); say("built the simulator with", os.path.basename(cc[0]))
n = dict(A=1500, B=1500) if a.quick else dict(A=5000, B=10000); nt = 1000 if a.quick else 10000
ARG = dict(A="10 15 0 15 {t} 5 6.5 1 {s} 0.01 0", B="20 1 1 15 {t} 5 0.03 1 {s} 0.03 1")
def dump(p, t, seed, m, k, r1, d):
    if len(glob.glob(os.path.join(d, "full_r*.bin"))) >= r1 and os.path.exists(os.path.join(d, "done")):
        return
    os.makedirs(d, exist_ok=True)
    sh([exe, "100", str(m)] + ARG[p].format(t=t, s=seed).split() + [str(k)], env=dict(MU_MODE="dumpfull", MU_DIR=d, REP_START="0", REP_END=str(r1))); open(os.path.join(d, "done"), "w").close()
for p in pols:
    dump(p, "none", dict(A=3801, B=3811)[p], 10000, 10, 1, os.path.join(work, f"train_{p}"))
    for t in ("none", "radio1"):
        dump(p, t, dict(A=2701, B=2702)[p] + (7000 if a.quick else 0), n[p], nt, reps, os.path.join(work, f"eval_{p}_{t}"))
say("patients ready")
# 2. training and prediction, one process per model
jobs = [(p, K) for K in sorted(Ks, reverse=True) for p in pols]; run, done, t0 = [], 0, time.time()
def start(i, p, K):
    pre = "import bncde_run as b, sys; "
    if a.quick:
        pre += "b.MC_PRED = 10; tr = lambda: b.train(W, P, K, max_epochs=2, limit=320); "
    else:
        pre += "tr = lambda: b.train(W, P, K); "
    code = pre.replace("W, P, K", f"{work!r}, {p!r}, {K}") + "tr(); " + "; ".join(f"b.predict({work!r}, {p!r}, {K}, {t!r}, 0, {reps})" for t in ("none", "radio1") if not (p == "B" and t == "radio1" and K == 5))
    env = dict(os.environ, BNCDE_DIR=os.path.join(H, "Bayesian-Neural-CDE"), PYTHONWARNINGS="ignore")
    if ng: env["CUDA_VISIBLE_DEVICES"] = str(i % ng)
    log = open(os.path.join(work, f"bncde_{p}_{K}.log"), "a", encoding="utf-8")
    return (p, K, subprocess.Popen([sys.executable, "-u", "-c", code], cwd=H, env=env, stdout=log, stderr=subprocess.STDOUT))
say(len(jobs), "models,", par, "at a time; one line per epoch in", work); i = 0; last = 0; bad = 0
while jobs or run:
    while jobs and len(run) < par:
        run.append(start(i, *jobs.pop(0))); i += 1
    time.sleep(5)
    for r in run[:]:
        if r[2].poll() is not None:
            run.remove(r); done += 1; bad += r[2].returncode != 0; say("finished" if r[2].returncode == 0 else "FAILED (see its log)", f"BNCDE {r[0]} K={r[1]}")
    if time.time() - last > (20 if a.quick else 600):
        last = time.time()
        for p, K, _ in run:
            x = [l for l in open(os.path.join(work, f"bncde_{p}_{K}.log"), encoding="utf-8").read().splitlines() if "epoch" in l or "rep" in l]
            if x: say("  ", x[-1])
# 3. calibration, criteria, zip
if not bad:
    sh([sys.executable, os.path.join(H, "calib_bncde.py"), work, os.path.join(work, "out"), "0", str(reps)] + [str(k) for k in sorted(Ks)], cwd=H)
    r = sh([sys.executable, os.path.join(H, "summarise.py"), "bncde_raw.csv"], cwd=os.path.join(work, "out")); print(r.stdout); open(os.path.join(work, "out", "criteria.txt"), "w", encoding="utf-8").write(r.stdout)
z = os.path.join(H, f"results_bncde_{'quick_' if a.quick else ''}{datetime.datetime.now():%Y%m%d_%H%M}.zip")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
    for q in glob.glob(os.path.join(work, "out", "*")) + glob.glob(os.path.join(work, "*.log")):          # the trained weights stay in the work folder
        f.write(q, os.path.basename(q))
say("done" if not bad else f"{bad} model(s) failed; the logs are in the zip", f"{(time.time() - t0) / 3600:.1f} h; bring back", z, f"({os.path.getsize(z) / 1e6:.1f} MB)")
