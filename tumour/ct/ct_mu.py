"""
ct_mu.py -- train the Causal Transformer (CT, Melnychuk et al. 2022; public code, unmodified) on factual
trajectories from our simulator and write its counterfactual point predictions mu(X_1) for the units of
seqconf_main.c.

A run directory (experiments/main/ct_runs/<name>/) holds
    setting.json          {"targets": ["none", "radio1"], "hparams": "1", "ct_seed": 10, "epochs": 150, ...}
                          optional: "outcome_transform": "log" (train and roll out on log(volume + 1e-3)),
                                    "data_from": "../A" (use train/val/units of another run directory)
    train.bin, val.bin    factual trajectories (ct_trainset.c)
    units/units_rNNN.bin  histories of the nuisance / calibration / test units (seqconf_main.c, MU_MODE=dump)
and receives
    mu/mu_rNNN.bin        predicted tumour volume at T0 + K under each target sequence, K = 1..Kmax
    ct_model.pt, diag.json, mu/done.txt

Prediction: the history up to T0 is fed as observed; the target actions are fed for days T0..T0+K-1 and the
outcome is rolled forward autoregressively (CT's own multi-step scheme: each predicted volume becomes the
previous outcome of the next step).

Usage:  python ct_mu.py --run <dir> [--smoke] [--mock]
  --smoke  1 epoch on 256 patients, predictions for the first unit file only, written to <dir>/smoke/
  --mock   no torch: "next volume = current volume" (file-format test only)
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib
from contextlib import nullcontext

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CT_DIR = os.environ.get('CT_DIR', os.path.join(ROOT, 'CausalTransformer'))   # clone of the public CT code
TARGET_CODES = {'none': 0, 'chemo1': 1, 'radio1': 2, 'both': 3}
MAGIC_T, MAGIC_U, MAGIC_M = 0x31545153, 0x31555153, 0x314D5153


def target_actions(code, km):
    """action codes (chemo + 2 * radio) for steps 0..km-1 of the target sequence"""
    if code == 0:
        return [0] * km
    if code == 1:
        return [1] + [0] * (km - 1)
    if code == 2:
        return [2] + [0] * (km - 1)
    return [3] * km


class Reader:
    def __init__(self, path):
        self.b = open(path, 'rb').read()
        self.off = 0

    def take(self, dtype, count):
        a = np.frombuffer(self.b, dtype=dtype, count=count, offset=self.off)
        self.off += a.nbytes
        return a


def read_trainset(path):
    r = Reader(path)
    h = r.take('<i4', 8)
    assert h[0] == MAGIC_T, f'{path}: not a training-set file'
    n, L = int(h[2]), int(h[3])
    typ = r.take('i1', n).astype(np.float64)
    sl = r.take('<i4', n).astype(np.float64)
    V = r.take('<f4', n * L).reshape(n, L).astype(np.float64)
    Cd = r.take('<f4', n * L).reshape(n, L).astype(np.float64)
    Rd = r.take('<f4', n * L).reshape(n, L).astype(np.float64)
    ac = r.take('u1', n * L).reshape(n, L).astype(np.float64)
    ar = r.take('u1', n * L).reshape(n, L).astype(np.float64)
    return {'cancer_volume': V, 'chemo_dosage': Cd, 'radio_dosage': Rd, 'chemo_application': ac,
            'radio_application': ar, 'sequence_lengths': sl, 'patient_types': typ}


def subset(raw, m):
    return {k: v[:m].copy() for k, v in raw.items()}


def read_units(path):
    b = open(path, 'rb').read()
    crc = zlib.crc32(b) & 0xFFFFFFFF
    r = Reader(path)
    h = r.take('<i4', 8)
    assert h[0] == MAGIC_U, f'{path}: not a unit file'
    n_nu, n_ca, n_te, T0, KM, rep = (int(x) for x in h[2:8])
    N = n_nu + n_ca + n_te
    typ = r.take('i1', N).astype(np.float64)
    V = r.take('<f4', N * (T0 + 1)).reshape(N, T0 + 1).astype(np.float64)
    ac = r.take('u1', N * T0).reshape(N, T0).astype(np.int64)
    ar = r.take('u1', N * T0).reshape(N, T0).astype(np.int64)
    assert r.off == len(b), f'{path}: size mismatch'
    return dict(N=N, T0=T0, KM=KM, rep=rep, crc=crc, type=typ, V=V, a=ac + 2 * ar)


def write_mu(path, N, KM, rep, crc, codes, vol):
    h = np.array([MAGIC_M, 1, N, len(codes), KM, rep, crc, 0], dtype='<u4')
    with open(path + '.tmp', 'wb') as f:
        f.write(h.tobytes())
        f.write(np.asarray(codes, dtype='<i4').tobytes())
        f.write(np.ascontiguousarray(vol, dtype='<f4').tobytes())
    os.replace(path + '.tmp', path)


def rollout(step_fn, U, codes, scal):
    """autoregressive K-step prediction under each target sequence; returns volumes [ntg, N, KM]"""
    N, T0, KM = U['N'], U['T0'], U['KM']
    vm, vs, pm, ps = scal
    Lp = T0 + KM                       # positions 0 .. T0+KM-1; output at position j = volume at day j+1
    po = np.zeros((N, Lp, 1))
    po[:, :T0 + 1, 0] = (U['V'] - vm) / vs
    st = ((U['type'] - pm) / ps)[:, None]
    eye = np.eye(4)
    out = np.zeros((len(codes), N, KM), dtype=np.float32)
    for ti, code in enumerate(codes):
        a = np.zeros((N, Lp), dtype=np.int64)
        a[:, :T0] = U['a']
        a[:, T0:T0 + KM] = np.asarray(target_actions(code, KM))[None, :]
        cur = eye[a]                                                       # one-hot: none, chemo, radio, both
        prev = np.concatenate([np.zeros((N, 1, 4)), cur[:, :-1]], axis=1)  # zero-init previous treatment
        pos = po.copy()
        for s in range(KM):
            j = T0 + s
            p = step_fn(prev[:, :j + 1], pos[:, :j + 1], st, cur[:, :j + 1])[:, j]
            out[ti, :, s] = p * vs + vm
            if s < KM - 1:
                pos[:, j + 1, 0] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--mock', action='store_true')
    ap.add_argument('--batch', type=int, default=8192)
    args = ap.parse_args()
    run = os.path.abspath(args.run)
    st = json.load(open(os.path.join(run, 'setting.json')))
    codes = [TARGET_CODES[t] for t in st.get('targets', ['none', 'radio1'])]
    outdir = os.path.join(run, 'smoke') if args.smoke else run
    mudir = os.path.join(outdir, 'mu')
    os.makedirs(mudir, exist_ok=True)
    data = os.path.abspath(os.path.join(run, st.get('data_from', '.')))   # train/val/units may be shared with another run
    unit_files = sorted(glob.glob(os.path.join(data, 'units', 'units_r*.bin')))
    if args.smoke:
        unit_files = unit_files[:1]
    if not unit_files:
        sys.exit('no unit files')
    t_start = time.time()
    diag = {'setting': st, 'smoke': args.smoke, 'mock': args.mock}

    raw_tr = read_trainset(os.path.join(data, 'train.bin'))
    raw_va = read_trainset(os.path.join(data, 'val.bin'))
    # optional outcome transform: CT is trained and rolled out on log(volume + LOG_C) instead of the volume
    # (the CT code is unchanged; only the numbers fed to it differ).  Default: none (the repository protocol).
    log_out = st.get('outcome_transform', 'none') == 'log'
    LOG_C = float(st.get('log_offset', 1e-3))
    if log_out:
        for raw in (raw_tr, raw_va):
            raw['cancer_volume'] = np.log(raw['cancer_volume'] + LOG_C)
    diag['outcome_transform'] = 'log' if log_out else 'none'
    if args.smoke:
        raw_tr, raw_va = subset(raw_tr, 256), subset(raw_va, 64)

    if args.mock:
        # scaling as in CT's get_scaling_params (active entries only)
        act = np.concatenate([raw_tr['cancer_volume'][i, :int(l)] for i, l in enumerate(raw_tr['sequence_lengths'])])
        scal = (act.mean(), act.std(), raw_tr['patient_types'].mean(), raw_tr['patient_types'].std())

        def step_fn(prev, pos, stat, cur):
            out = np.zeros(pos.shape[:2])
            out[:, :] = pos[:, :, 0]       # persistence forecast (test of the bookkeeping only)
            return out
    else:
        sys.path.insert(0, CT_DIR)
        import torch
        from omegaconf import OmegaConf
        from hydra import initialize_config_dir, compose
        from hydra.utils import instantiate
        from pytorch_lightning import Trainer
        from pytorch_lightning.utilities.seed import seed_everything
        from src.models.utils import AlphaRise
        from src.data.cancer_sim.dataset import SyntheticCancerDataset
        from src.data.dataset_collection import SyntheticDatasetCollection
        from src.data.cancer_sim.cancer_simulation import TUMOUR_DEATH_THRESHOLD
        torch.set_default_dtype(torch.double)

        def make_ds(raw, name):
            ds = SyntheticCancerDataset.__new__(SyntheticCancerDataset)
            ds.data = raw
            ds.subset_name = name
            ds.processed = ds.processed_sequential = ds.processed_autoregressive = ds.exploded = False
            ds.treatment_mode = 'multiclass'
            ds.norm_const = TUMOUR_DEATH_THRESHOLD
            return ds

        class ExtCollection(SyntheticDatasetCollection):
            def __init__(self, train_f, val_f, seed, horizon):
                super().__init__()
                self.seed = seed
                self.train_f, self.val_f = train_f, val_f
                self.projection_horizon = horizon
                self.autoregressive, self.has_vitals = True, False
                self.train_scaling_params = train_f.get_scaling_params()

            def process_data_multi(self):
                self.train_f.process_data(self.train_scaling_params)
                self.val_f.process_data(self.train_scaling_params)
                self.processed_data_multi = True

        seed = int(st.get('ct_seed', 10))
        OmegaConf.register_new_resolver('sum', lambda x, y: x + y, replace=True)
        with initialize_config_dir(config_dir=os.path.join(CT_DIR, 'config'), job_name='ct_mu'):
            cfg = compose(config_name='config.yaml',
                          overrides=['+dataset=cancer_sim', '+backbone=ct',
                                     "+backbone/ct_hparams/cancer_sim_domain_conf='%s'" % st.get('hparams', '1'),
                                     f'exp.seed={seed}', 'exp.logging=False'])
        OmegaConf.set_struct(cfg, False)
        cfg.dataset.max_seq_length = int(raw_tr['cancer_volume'].shape[1])
        cfg.exp.max_epochs = 1 if args.smoke else int(st.get('epochs', cfg.exp.max_epochs))
        cfg.model.dim_outcomes, cfg.model.dim_treatments = 1, 4
        cfg.model.dim_vitals, cfg.model.dim_static_features = 0, 1

        seed_everything(seed)
        coll = ExtCollection(make_ds(raw_tr, 'train'), make_ds(raw_va, 'val'), seed, int(cfg.dataset.projection_horizon))
        coll.process_data_multi()
        model = instantiate(cfg.model.multi, cfg, coll, _recursive_=False)
        trainer = Trainer(gpus=eval(str(cfg.exp.gpus)), logger=None, max_epochs=cfg.exp.max_epochs,
                          callbacks=[AlphaRise(rate=cfg.exp.alpha_rate)], terminate_on_nan=True,
                          gradient_clip_val=cfg.model.multi.max_grad_norm, checkpoint_callback=False,
                          default_root_dir=outdir)
        t0 = time.time()
        trainer.fit(model)
        diag['train_seconds'] = time.time() - t0
        val_orig, val_all = model.get_normalised_masked_rmse(coll.val_f)
        diag['val_rmse_orig'], diag['val_rmse_all'] = float(val_orig), float(val_all)
        torch.save(model.state_dict(), os.path.join(outdir, 'ct_model.pt'))
        mean, std = coll.train_scaling_params
        scal = (float(mean['cancer_volume']), float(std['cancer_volume']),
                float(mean['patient_types']), float(std['patient_types']))
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.eval()
        if getattr(model, 'ema_non_treatment', None) is not None and hasattr(model.ema_non_treatment, 'to'):
            model.ema_non_treatment.to(device)
        use_ema = bool(cfg.exp.weights_ema) and getattr(model, 'ema_non_treatment', None) is not None
        diag['device'], diag['ema'] = str(device), use_ema
        bs = args.batch

        def step_fn(prev, pos, stat, cur):
            n, lq = prev.shape[:2]
            res = np.empty((n, lq))
            ctx = model.ema_non_treatment.average_parameters() if use_ema else nullcontext()
            with torch.no_grad(), ctx:
                for i in range(0, n, bs):
                    m = min(bs, n - i)
                    batch = {'prev_treatments': torch.from_numpy(np.ascontiguousarray(prev[i:i + m])).to(device),
                             'prev_outputs': torch.from_numpy(np.ascontiguousarray(pos[i:i + m])).to(device),
                             'static_features': torch.from_numpy(np.ascontiguousarray(stat[i:i + m])).to(device),
                             'current_treatments': torch.from_numpy(np.ascontiguousarray(cur[i:i + m])).to(device),
                             'active_entries': torch.ones((m, lq, 1), dtype=torch.double, device=device)}
                    _, outcome, _ = model(batch)
                    res[i:i + m] = outcome[..., 0].double().cpu().numpy()
            return res

    diag['scaling'] = {'volume_mean': scal[0], 'volume_std': scal[1], 'type_mean': scal[2], 'type_std': scal[3]}
    t0 = time.time()
    for uf in unit_files:
        U = read_units(uf)
        if log_out:
            U['V'] = np.log(U['V'] + LOG_C)
        vol = rollout(step_fn, U, codes, scal)
        if log_out:
            vol = (np.exp(vol.astype(np.float64)) - LOG_C).astype(np.float32)
        write_mu(os.path.join(mudir, 'mu_r%03d.bin' % U['rep']), U['N'], U['KM'], U['rep'], U['crc'], codes, vol)
        print(f"{os.path.basename(uf)}: N={U['N']} mean predicted volume by K: "
              + ' '.join(f'{x:.2f}' for x in vol[0].mean(axis=0)), flush=True)
    diag['predict_seconds'] = time.time() - t0
    diag['n_unit_files'] = len(unit_files)
    diag['total_seconds'] = time.time() - t_start
    json.dump(diag, open(os.path.join(outdir, 'diag.json'), 'w'), indent=1)
    open(os.path.join(mudir, 'done.txt'), 'w').write(time.strftime('%Y-%m-%dT%H:%M:%S') + '\n')
    print('finished', json.dumps(diag), flush=True)


if __name__ == '__main__':
    main()
