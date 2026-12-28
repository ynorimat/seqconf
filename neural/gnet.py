"""gnet.py -- G-Net (Li et al. 2021) for the tumour benchmark: an LSTM predicts the conditional mean of the next day's change of the
log tumour volume given the history and the action; counterfactual outcomes are simulated forward under the target sequence with
residuals drawn from the empirical residuals on held-out patients (g-computation by Monte Carlo).
Our own implementation. The outcome is modelled on the log scale, which suits this benchmark better than the volume."""
import numpy as np, torch, torch.nn as nn

LV_CAP = float(np.log(4 / 3 * np.pi * (13.0 / 2) ** 3))
EPSV = 1e-12


def inputs(u, tmax):
    """x[i, t] = (log volume, last change, chemo, radio, type 2, type 3) for days t = 1 .. tmax, with the action taken on day t"""
    lv = np.log(np.maximum(u["V"], EPSV))
    a = u["A"]
    t = np.arange(1, tmax + 1)
    x = np.stack([lv[:, t], lv[:, t] - lv[:, t - 1], a[:, t] & 1, a[:, t] >> 1,
                  np.repeat((u["type"] == 2)[:, None], tmax, 1), np.repeat((u["type"] == 3)[:, None], tmax, 1)], 2)
    return torch.tensor(x, dtype=torch.float32)


class GNet(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(6, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + 6, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.register_buffer("mx", torch.zeros(6)); self.register_buffer("sx", torch.ones(6))
        self.register_buffer("sy", torch.ones(1)); self.register_buffer("res", torch.zeros(1))
        self.arm = None; self.by_arm = False       # by_arm: draw the residual among held-out days with the same treatment

    def forward(self, x, state=None):
        z = (x - self.mx) / self.sx
        o, state = self.lstm(z, state)
        return self.head(torch.cat([o, z], -1))[..., 0] * self.sy, state


def train_gnet(tr, va, seed, T0, KM, hidden=64, epochs=200, patience=15, lr=3e-3, batch=256, device="cpu", log=False):
    torch.manual_seed(seed)
    net = GNet(hidden).to(device)
    tm = T0 + KM - 1

    def pack(u):
        x = inputs(u, tm)
        lv = np.log(np.maximum(u["V"], EPSV)); t = np.arange(1, tm + 1)
        y = torch.tensor(lv[:, t + 1] - lv[:, t], dtype=torch.float32)
        ok = torch.tensor(t[None] + 1 < (T0 + u["absf"])[:, None])      # both days before death or recovery
        return x.to(device), torch.where(ok.to(device), y.to(device), torch.zeros(1, device=device)), ok.to(device)
    x, y, ok = pack(tr); xv, yv, okv = pack(va)
    net.mx.copy_(x[ok].mean(0)); net.sx.copy_(x[ok].std(0).clamp_min(1e-6)); net.sy.copy_(y[ok].std())
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    best, bad, state = np.inf, 0, None
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        p = torch.randperm(len(x), generator=g).to(device)
        for i in range(0, len(x), batch):
            b = p[i:i + batch]
            loss = (((net(x[b])[0] - y[b]) / net.sy) ** 2 * ok[b]).sum() / ok[b].sum()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        with torch.no_grad():
            v = float((((net(xv)[0] - yv) / net.sy) ** 2 * okv).sum() / okv.sum())
        if v < best - 1e-5:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad == patience // 2:
                for q in opt.param_groups: q["lr"] *= 0.3
            if bad >= patience:
                break
    net.load_state_dict(state)
    with torch.no_grad():
        r = (yv - net(xv)[0])[okv]
        code = (xv[okv][:, 2] + 2 * xv[okv][:, 3]).long()
    net.res = r.detach().clone(); net.arm = [r[code == a].detach().clone() for a in range(4)]
    if log:
        print(f"seed {seed}: {ep + 1} epochs, validation mse / var {best:.4f}, residual sd {float(r.std()):.4f}", flush=True)
    return net


@torch.no_grad()
def simulate(nets, u, idx, k, tgt, T0, KM, M, gen, device="cpu", chunk=1000):
    """simulated diameters [len(idx), KM - k, M] at days T0 + k + 1 .. T0 + KM, started from the observed history up to day T0 + k,
    under the target actions of days T0 + k .. T0 + KM - 1. Several nets: an equal mixture (deep ensemble)."""
    nets = nets if isinstance(nets, (list, tuple)) else [nets]
    out = np.empty((len(idx), KM - k, M), dtype=np.float32)
    per = [len(p) for p in np.array_split(np.arange(M), len(nets))]
    sub = {q: u[q][idx] for q in ("V", "A", "type")}
    x_all = inputs(sub, T0 + k)                       # days 1 .. T0 + k; the action on the last day is replaced by the target
    for i in range(0, len(idx), chunk):
        x = x_all[i:i + chunk].to(device); n = len(x); pos = 0
        for net, m in zip(nets, per):
            if m == 0:
                continue
            _, (h, c) = net(x[:, :-1])
            h = h.repeat_interleave(m, 1); c = c.repeat_interleave(m, 1)
            cur = x[:, -1].repeat_interleave(m, 0).clone()
            for j in range(k, KM):
                cur[:, 2] = tgt[j] & 1; cur[:, 3] = tgt[j] >> 1
                mu, (h, c) = net(cur[:, None], (h, c))
                pool = net.arm[tgt[j]] if net.by_arm and len(net.arm[tgt[j]]) >= 50 else net.res
                r = pool[torch.randint(len(pool), (n * m,), generator=gen, device=device)]
                d = mu[:, 0] + r
                dead = cur[:, 0] >= LV_CAP
                lv = torch.where(dead, cur[:, 0], (cur[:, 0] + d).clamp_max(LV_CAP))
                cur[:, 1] = torch.where(dead, torch.zeros_like(d), d); cur[:, 0] = lv
                dm = 2 * (torch.exp(lv.double()) / (4 / 3 * np.pi)) ** (1 / 3)
                out[i:i + n, j - k, pos:pos + m] = dm.reshape(n, m).cpu().numpy()
            pos += m
    return out
