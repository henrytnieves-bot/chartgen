"""Onset-conditioned instrument classifiers: train all jobs, save class probabilities for IC dev / real (MDB+ENST) / detected events.
Usage: CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/osc_run.py <cym|tom> [variants=lr,cnn,cnnctx] [seeds=3]
Jobs (cym): e1 (train ICache train), e2_d1..3 (ENST 2 drummers), e2_enst2mdb, e2_mdb2enst, e3_d1..3 (IC + ENST 2 drummers, joint 50/50),
 e3_all (IC + all ENST).  tom: e1 only (ENST has no high-tom labels; MDB has 30 high / 60 low).  Output: osc/res/<task>_<job>_<variant>_s<seed>.npz
Windows are 84 frames [-10,+74); the model sees [-8,+72) (center crop; training jitter +-2 frames).  Class-balanced sampling.
Joint training: every batch is 50% ICache, 50% ENST (balanced classes within each source).  No tuning on MDB/ENST (fixed hyper-parameters)."""
import sys, os, time, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUT = "/Volumes/maxone/chartgen/instruments/osc/"
os.makedirs(OUT + "vfy_res", exist_ok=True)
task = sys.argv[1]; variants = (sys.argv[2] if len(sys.argv) > 2 else "lr,cnn,cnnctx").split(","); NS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
K = 3 if task == "cym" else 2
STEPS = 1200; BS = 256
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

class D:
    def __init__(s, X, y, cid, C, **meta): s.X, s.y, s.cid, s.C, s.meta = X, np.asarray(y), np.asarray(cid), C, meta; s._lr = None
    def __len__(s): return len(s.y)
def sub(d, idx): return D(d.X, d.y[idx], d.cid[idx], d.C, **{k: v[idx] for k, v in d.meta.items()}) if False else None

ICX = np.load(OUT + f"ic_{task}_X.npy"); icm = dict(np.load(OUT + f"ic_{task}_meta.npz")); ICC = np.load(OUT + f"ic_{task}_ctx.npy")
RX = np.load(OUT + f"real_{task}_X.npy"); rm = dict(np.load(OUT + f"real_{task}_meta.npz")); RC = np.load(OUT + f"real_{task}_ctx.npy")
if task == "cym":
    DX = np.load(OUT + "det_X.npy"); dm = dict(np.load(OUT + "det_meta.npz")); DC = np.load(OUT + "det_ctx.npy")
log(f"ic {ICX.shape} real {RX.shape}")
sel = np.where(icm["split"] == "train")[0][::7][:4000]
flat = ICX[sel].astype(np.float32).reshape(-1, 84); MU = flat.mean(0); SD = flat.std(0) + 1e-3; del flat
tr_idx = np.where(icm["split"] == "train")[0]; dev_idx = np.where(icm["split"] == "dev")[0]
real_drum = np.array([int(n.split("/")[1][1]) if n.startswith("enst") else 0 for n in rm["names"]])[rm["track"]]
is_enst = rm["bench"] == "enst"; is_mdb = rm["bench"] == "mdb"

# ---- LR pooled features
def pooled(W):  # W [N,80,84] f32 (onset at index 8)
    a = W[:, 8:13].mean(1); s = W[:, 13:38].mean(1); t = W[:, 38:80].mean(1)
    g = W[:, 8:80].reshape(len(W), 72, 12, 7).mean(3)  # [N,72,12]
    tt = np.arange(72) - 35.5; slope = (g * tt[None, :, None]).sum(1) / (tt ** 2).sum()
    return np.concatenate([a, s, t, slope * 10], 1)
def lr_feats(X, idx):
    out = []
    for i in range(0, len(idx), 4000):
        out.append(pooled(X[np.sort(idx[i:i + 4000])][:, 2:82].astype(np.float32)))
    return np.concatenate(out)

class Net(nn.Module):
    def __init__(s, ch):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        s.f = nn.Sequential(blk(ch, 16), nn.MaxPool2d(2), blk(16, 32), nn.MaxPool2d(2), blk(32, 48), nn.MaxPool2d(2), blk(48, 64), nn.AdaptiveAvgPool2d((5, 5)))
        s.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64 * 25, 64), nn.ReLU(), nn.Linear(64, K))
    def forward(s, x): return s.h(s.f(x))

mu_t = lambda dev: torch.from_numpy(MU).to(dev); sd_t = lambda dev: torch.from_numpy(SD).to(dev)
def make_input(w, c, ctx, dev):
    w = (torch.from_numpy(w).to(dev).float() - mu_t(dev)) / sd_t(dev)
    if not ctx: return w.unsqueeze(1)
    c = (torch.from_numpy(c).to(dev).float() - mu_t(dev)) / sd_t(dev)
    return torch.stack([w, c, w - c], 1)

def batch_idx(rng, groups):
    """groups: list of (X, y, idx_array, ctxid, C, mass).  returns list of (g, sample idx) with class-balanced draw."""
    cnt = rng.multinomial(BS, [g[5] for g in groups]); out = []
    for g, n in zip(groups, cnt):
        if n == 0: continue
        _, y, idx, cid, C, _ = g
        cl = [c for c in range(K) if (y[idx] == c).any()]
        byc = {c: idx[y[idx] == c] for c in cl}
        cs = rng.choice(cl, n); pick = np.array([byc[c][rng.integers(len(byc[c]))] for c in cs])
        out.append((g, pick))
    return out

def gather(g, pick, off):
    X, y, idx, cid, C, _ = g
    o = np.sort(pick) if False else pick
    rows = off[:, None] + np.arange(80)[None]
    return X[o[:, None], rows], C[cid[o]][:, 2:82], y[o]

def train_cnn(groups, ctx, seed, dev):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(3 if ctx else 1).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=STEPS)
    for st in range(STEPS):
        net.train(); xs, cs, ys = [], [], []
        for g, pick in batch_idx(rng, groups):
            off = rng.integers(0, 5, len(pick)); w, c, y = gather(g, pick, off); xs.append(w); cs.append(c); ys.append(y)
        x = make_input(np.concatenate(xs).astype(np.float32), np.concatenate(cs).astype(np.float32), ctx, dev); y = torch.from_numpy(np.concatenate(ys)).to(dev)
        loss = F.cross_entropy(net(x), y); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if st % 400 == 0: log(f"   step {st} loss {loss.item():.3f}")
    return net

@torch.no_grad()
def pred_cnn(net, X, idx, cid, C, ctx, dev):
    net.eval(); out = []
    for i in range(0, len(idx), 512):
        j = idx[i:i + 512]
        x = make_input(X[j][:, 2:82].astype(np.float32), C[cid[j]][:, 2:82].astype(np.float32), ctx, dev)
        out.append(F.softmax(net(x), 1).cpu().numpy())
    return np.concatenate(out)

def train_lr(groups, seed):
    torch.manual_seed(seed)
    Fs, ys, ws = [], [], []
    for X, y, idx, cid, C, mass in groups:
        f = lr_feats(X, idx); order = np.argsort(idx); Fs.append(f); yy = y[np.sort(idx)]; ys.append(yy)
        cl = [c for c in range(K) if (yy == c).any()]
        w = np.array([mass / (len(cl) * (yy == c).sum()) for c in yy]); ws.append(w)
    Fm = np.concatenate(Fs); m = Fm.mean(0); s = Fm.std(0) + 1e-6
    x = torch.from_numpy((Fm - m) / s).float(); y = torch.from_numpy(np.concatenate(ys)); w = torch.from_numpy(np.concatenate(ws)).float(); w = w / w.sum()
    lin = nn.Linear(x.shape[1], K); opt = torch.optim.Adam(lin.parameters(), 0.03)
    for it in range(400):
        loss = (F.cross_entropy(lin(x), y, reduction="none") * w).sum() + 1e-3 * (lin.weight ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return lin, m, s

def pred_lr(model, X, idx):
    lin, m, s = model
    with torch.no_grad(): return F.softmax(lin(torch.from_numpy((lr_feats(X, idx) - m) / s).float()), 1).numpy()

def G(X, y, idx, cid, C, mass): return (X, y, np.asarray(idx), cid, C, mass)
ic_g = lambda mass: G(ICX, icm["y"], tr_idx, icm["song"], ICC, mass)
rl_g = lambda mask, mass: G(RX, rm["y"], np.where(mask)[0], rm["track"], RC, mass)
jobs = {"e1": [ic_g(1.0)]}
if task == "cym":
    for d in (1, 2, 3):
        jobs[f"e2_d{d}"] = [rl_g(is_enst & (real_drum != d), 1.0)]
        jobs[f"e3_d{d}"] = [ic_g(0.5), rl_g(is_enst & (real_drum != d), 0.5)]
    jobs["e2_enst2mdb"] = [rl_g(is_enst, 1.0)]; jobs["e2_mdb2enst"] = [rl_g(is_mdb, 1.0)]; jobs["e3_all"] = [ic_g(0.5), rl_g(is_enst, 0.5)]

jobs = {k: v for k, v in jobs.items() if k in ("e1", "e3_d1", "e3_d2", "e3_d3", "e3_all")}
from common import gpu_slot
with gpu_slot(log):
    for jn, groups in jobs.items():
        for v in variants:
            for seed in [3]:
                fn = OUT + f"vfy_res/{task}_{jn}_{v}_s{seed}.npz"
                if os.path.exists(fn): continue
                t0 = time.time(); ctx = v == "cnnctx"
                if v == "lr":
                    mdl = train_lr(groups, seed)
                    p_ic = pred_lr(mdl, ICX, dev_idx); p_r = pred_lr(mdl, RX, np.arange(len(RX)))
                    p_d = pred_lr(mdl, DX, np.arange(len(DX))) if task == "cym" else np.zeros((0, K))
                else:
                    net = train_cnn(groups, ctx, seed, "mps")
                    p_ic = pred_cnn(net, ICX, dev_idx, icm["song"], ICC, ctx, "mps"); p_r = pred_cnn(net, RX, np.arange(len(RX)), rm["track"], RC, ctx, "mps")
                    p_d = pred_cnn(net, DX, np.arange(len(DX)), dm["track"], DC, ctx, "mps") if task == "cym" else np.zeros((0, K))
                    if seed == 0 and jn == "e1": log(f"params {sum(p.numel() for p in net.parameters())}")
                np.savez(fn, p_ic=p_ic.astype(np.float32), p_real=p_r.astype(np.float32), p_det=p_d.astype(np.float32), dev_idx=dev_idx)
                acc = (p_r.argmax(1) == rm["y"])[is_enst].mean()
                log(f"{task} {jn} {v} s{seed} done {time.time()-t0:.0f}s  ENST acc {acc:.3f}")
