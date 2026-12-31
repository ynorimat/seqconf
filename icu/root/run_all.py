"""run_all.py -- everything for the intensive-care part: data, 4 settings x 100 repetitions, checks, tables, zip to bring back.
python run_all.py [--quick] [--workers N] [--reps 100] [--cohort FILE]
Finished jobs are skipped, so the same command can be started again after an interruption."""
import argparse, concurrent.futures as cf, csv, datetime, glob, gzip, hashlib, os, platform, shutil, subprocess, sys, time, urllib.request, zipfile
H = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(H, "data")
ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true"); ap.add_argument("--workers", type=int, default=0)
ap.add_argument("--reps", type=int, default=100); ap.add_argument("--cohort", default=""); ap.add_argument("--out", default="")
a = ap.parse_args()
OUT = os.path.abspath(a.out or os.path.join(H, "out_quick" if a.quick else "out")); os.makedirs(os.path.join(OUT, "parts"), exist_ok=True); os.makedirs(os.path.join(OUT, "log"), exist_ok=True); os.makedirs(D, exist_ok=True)
SHA = "f53c8a79c3dc2f84483d9baf25c28f568eab0831a7f3d8ab04cbacc923aee7bc"          # uncompressed content of the packed data file used in the paper
URL = os.environ.get("PN19_URL") or "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/training_set{}/p{}.psv"   # PhysioNet/CinC Challenge 2019, CC BY 4.0


def say(*x):
    s = f"{datetime.datetime.now():%m-%d %H:%M:%S} " + " ".join(map(str, x)); print(s, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a", encoding="utf-8") as f: f.write(s + "\n")


def stop(*x):
    say("STOPPED:", *x); sys.exit(1)


def good_cohort(p):
    import numpy as np
    try:
        c = np.load(p, allow_pickle=False); return c["X"].shape == (29795, 25, 20)
    except Exception:
        return False


def fetch(job):
    tag, pid = job; fn = os.path.join(D, "raw", tag, f"p{pid}.psv")
    if os.path.exists(fn) and os.path.getsize(fn) > 0: return 0
    for i in range(6):
        try:
            b = urllib.request.urlopen(URL.format(tag, pid), timeout=60).read()
            if not b.startswith(b"HR|"): raise IOError("unexpected content")
            with open(fn + ".tmp", "wb") as f: f.write(b)
            os.replace(fn + ".tmp", fn); return 1
        except Exception as e:
            err = e; time.sleep(2 ** i)
    raise IOError(f"{tag} {pid}: {err}")


def cohort():
    """data/cohort_L25.npz: given, already there, found next to this folder (earlier packages), or built from PhysioNet"""
    dst = os.path.join(D, "cohort_L25.npz")
    if a.cohort:
        if not good_cohort(a.cohort): stop("not the cohort file of the paper:", a.cohort)
        return os.path.abspath(a.cohort)
    if os.path.exists(dst) and good_cohort(dst): return dst
    up = os.path.dirname(H)
    for root in (up, os.path.dirname(up)):
        for pat in ("*/cohort_L25.npz", "*/icu/cohort_L25.npz", "*/data/cohort_L25.npz", "*/*/icu/cohort_L25.npz", "*/*/data/cohort_L25.npz"):
            for p in sorted(glob.glob(os.path.join(root, pat))):
                if good_cohort(p): say("cohort found:", p); shutil.copy(p, dst); return dst
    pk = os.path.join(D, "physionet2019_training.psv.gz")
    if not os.path.exists(pk):
        order = [l.strip().split("|") for l in open(os.path.join(H, "patient_order.txt")) if l.strip()]
        for s in "AB": os.makedirs(os.path.join(D, "raw", s), exist_ok=True)
        say("downloading", len(order), "small files from PhysioNet (CC BY 4.0) into data/raw; this can be interrupted and resumed"); t0 = time.time()
        with cf.ThreadPoolExecutor(32) as ex:
            for i, _ in enumerate(ex.map(fetch, order), 1):
                if i % 4000 == 0: say("  ", i, "files", f"{time.time() - t0:.0f} s")
        r = subprocess.run([sys.executable, os.path.join(H, "pack_physionet.py"), os.path.join(D, "raw", "A"), os.path.join(D, "raw", "B"), pk + ".tmp", os.path.join(H, "patient_order.txt")], capture_output=True, text=True)
        if r.returncode: stop("packing failed:", r.stdout[-500:], r.stderr[-500:])
        os.replace(pk + ".tmp", pk)
    h = hashlib.sha256()
    with gzip.open(pk, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    raw = h.hexdigest()
    if raw != SHA:                                                                # line ends written as CR LF on Windows: compare the content without CR
        h = hashlib.sha256()
        with gzip.open(pk, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""): h.update(b.replace(b"\r", b""))
        raw = h.hexdigest()
    say("data file", "identical to the one of the paper" if raw == SHA else "DIFFERS from the one of the paper (the check of the published rows will show whether it matters)")
    r = subprocess.run([sys.executable, os.path.join(H, "pn19_prep.py"), pk, dst, "--lmax", "25"], capture_output=True, text=True)
    if r.returncode or not good_cohort(dst): stop("the cohort could not be built:", r.stdout[-500:], r.stderr[-1500:])
    say("cohort built"); return dst


SET = [("CF_none_g1", "none", 1), ("CF_none_g2", "none", 2), ("CF_t1first_g1", "t1first", 1), ("CF_t1first_g2", "t1first", 2)]
def job(j):
    nm, tg, gm, r0, r1, co = j; fin = os.path.join(OUT, "parts", f"{nm}_{r0:03d}.csv")
    if os.path.exists(fin): return nm, r0, 0, 0.
    tmp = fin + ".tmp"
    if os.path.exists(tmp): os.remove(tmp)
    cmd = [sys.executable, "-u", os.path.join(H, "pn19_root.py"), "--cohort", co, "--out", tmp, "--t0", "18", "--kmax", "6", "--rep_start", str(r0), "--reps", str(r1), "--n", "6000", "--n_test", "8000",
           "--seed", "21", "--dgp_seed", "11", "--f_vars", "MAP,O2Sat,Creatinine", "--h1_vars", "Resp,HR,Glucose", "--h2_vars", "Temp,DBP,Platelets", "--target", tg, "--gamma", str(gm)]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONWARNINGS="ignore"); t0 = time.time()
    with open(os.path.join(OUT, "log", f"{nm}_{r0:03d}.log"), "w", encoding="utf-8") as lf: rc = subprocess.call(cmd, env=env, stdout=lf, stderr=lf, cwd=H)
    if rc == 0: os.replace(tmp, fin)
    return nm, r0, rc, time.time() - t0


def main():
    import numpy, scipy, sklearn, pandas
    say(platform.platform(), "python", platform.python_version(), "numpy", numpy.__version__, "scipy", scipy.__version__, "scikit-learn", sklearn.__version__, "pandas", pandas.__version__, "cores", os.cpu_count())
    if shutil.disk_usage(H).free < 3e9: stop("less than 3 GB free on the disk")
    co = cohort(); reps = 1 if a.quick else a.reps; step = 1 if a.quick else 5
    jobs = [(n, t, g, r, min(r + step, reps), co) for r in range(0, reps, step) for n, t, g in (SET[3:] if a.quick else SET)]
    w = a.workers or max(1, min(len(jobs), (os.cpu_count() or 4) // 2 - 2)); t0 = time.time(); bad = []; done = 0
    say(len(jobs), "jobs,", w, "at a time")
    with cf.ThreadPoolExecutor(w) as ex:
        for nm, r0, rc, s in ex.map(job, jobs):
            done += 1
            if rc: bad.append((nm, r0))
            say("done" if rc == 0 else "FAILED", nm, "from repetition", r0, f"({s:.0f} s)", f"{done}/{len(jobs)}")
    for n, _, _ in SET:
        ps = sorted(glob.glob(os.path.join(OUT, "parts", n + "_*.csv")))
        if ps:
            with open(os.path.join(OUT, n + ".csv"), "w", newline="") as fo:
                for i, p in enumerate(ps):
                    L = open(p, newline="").read().splitlines(); fo.write("\n".join(L if i == 0 else L[1:]) + "\n")
    r = subprocess.run([sys.executable, os.path.join(H, "summarise_icu_root.py"), OUT, os.path.join(H, "refs")], capture_output=True, text=True, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1"))
    print(r.stdout); 
    if r.returncode: say("the summary failed:", r.stderr[-1500:])
    z = os.path.join(H, f"results_icu_root_{'quick_' if a.quick else ''}{datetime.datetime.now():%Y%m%d_%H%M}.zip")
    def pack(raw):
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as f:
            for p in glob.glob(os.path.join(OUT, "*.*")):
                if raw or not os.path.basename(p).startswith("CF_"): f.write(p, os.path.basename(p))
            for p in glob.glob(os.path.join(OUT, "log", "*.log")): f.write(p, "log/" + os.path.basename(p))
    pack(True)
    if os.path.getsize(z) > 45e6: pack(False); say("the repetition files stay in", OUT, "because the zip would exceed 45 MB")
    say(f"{len(bad)} job(s) failed; start 3_run.bat again" if bad else "finished", f"({(time.time() - t0) / 60:.0f} min). Bring back", os.path.basename(z), f"({os.path.getsize(z) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
