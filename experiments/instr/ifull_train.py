"""Full-scale instrument-supervised fine-tuning. Generalises ipilot_train.py.
Usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/ifull_train.py <control|full|full_aug> --seed 0 [--steps 12000]
  control : chart batches only, standard 8-column BCE (pos_weight 4).
  full    : odd steps chart (merged-colour loss on cymbal pair AND tom pair), even steps instrument
            (b_cym / g_cym separate, tom pair merged, masks respected). Instrument batch = 8 crops from the SFull train cache
            (rotating RAM shard) + 8 crops from ICache train, source egmd only (cond sep and clean).
  full_aug: as full + per-crop random spectral tilt / band-wise gain / overall level on instrument crops only (see aug_inst).
Chart data: the pilot's fixed RAM subset (relabel/sub_*, 2,193 songs x one 30 s window, original labels), song drawn uniformly.
Randomness is STATELESS and keyed by (seed, stream, batch index) so (a) resuming is exact w.r.t. data, and (b) the i-th chart batch of a seed is
identical in every variant (control uses chart batches 0..steps-1, full variants use 0..steps/2-1, same crops and same spec-augment draws).
Checkpoints: <out>/<variant>_s<seed>.pt (final), <out>/<variant>_s<seed>.resume.pt every 2000 steps (resumed automatically).
"""
from pathlib import Path
import argparse, json, math, os, resource, sys, threading, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np, torch
from common import gpu_slot
from chartgen.model import load, atomic_save
from chartgen.train_sft import spec_augment
from icache import ICache
from sfull import SFull
from ipilot_common import RELABEL, loss_fn

IFULL = "/Volumes/maxone/chartgen/instruments/ifull"
ap = argparse.ArgumentParser(); ap.add_argument("variant", choices=["control", "full", "full_aug"])
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--start", default="/Volumes/maxone/chartgen/checkpoints/sft_big.pt")
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--out_dir", default=IFULL)
ap.add_argument("--shard_hours", type=float, default=3.0, help="audio hours per RAM shard, for each of the SFull and E-GMD banks")
ap.add_argument("--shard_ib", type=int, default=150, help="instrument batches (= 300 steps) per shard")
ap.add_argument("--ckpt_every", type=int, default=2000)
a = ap.parse_args(); V, SEED, L = a.variant, a.seed, 400
NAME = f"{V}_s{SEED}"; OUT = os.path.join(a.out_dir, ""); os.makedirs(OUT, exist_ok=True)
dev = "mps"
log = lambda m: print(time.strftime("%H:%M:%S"), NAME, m, flush=True)
use_inst = V != "control"
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30   # macOS: bytes
log(f"args {vars(a)}")

def rng_for(stream, idx): return np.random.default_rng([SEED, stream, idx])   # 0 chart crops, 1 inst crops, 2 chart specaug, 3 shard, 4 aug, 5 inst specaug

# ---------------- chart subset (RAM)
SF = np.load(RELABEL / "sub_feats.npy"); SM = np.load(RELABEL / "sub_mask.npy"); SO = np.load(RELABEL / "sub_offs.npy"); SY = np.load(RELABEL / "sub_y2_O.npy")
log(f"chart subset {len(SO)} songs, {len(SF)} frames = {len(SF)/360000:.1f} h")

def pack(x, y, mk):
    return torch.from_numpy(np.stack(x)), torch.from_numpy(np.stack(y)), torch.from_numpy(np.stack(mk))

def chart_batch(ci, n=16):
    rng = rng_for(0, ci); xs, ys, ms = [], [], []
    for _ in range(n):
        o, l = SO[int(rng.integers(len(SO)))]; s = o + int(rng.integers(0, max(1, l - L))); e = min(s + L, o + l)
        x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
        x[:e-s] = SF[s:e]; y[:e-s] = SY[s:e] * 0.5; mk[:e-s] = SM[s:e]
        xs.append(x); ys.append(y); ms.append(mk)
    return pack(xs, ys, ms)

# ---------------- instrument data
class Bank:
    """Songs concatenated in RAM (float16 feats, uint8 y2/mask); crops weighted by song length."""
    def __init__(self, src, songs, d, buf=None):
        n = sum(s["len"] for s in songs); d = Path(d)
        rd = lambda name, arr: (open(d / name, "rb"), arr.offset, arr.dtype, arr.shape[1])
        fs = [rd("feats.npy", src.feats), rd("y2.npy", src.y2), rd("mask.npy", src.mask)]
        def read(h, g, l):   # explicit file read (no mmap): mapped pages would count towards the process RSS / footprint
            f, off, dt, w = h; f.seek(off + g * w * dt.itemsize); return np.fromfile(f, dtype=dt, count=l * w).reshape(l, w)
        # buf = preallocated (F, Y, M) of capacity >= n, re-used between shards (no allocator growth); views of the first n rows are used
        F, Y, M = buf if buf is not None else (np.empty((n, 84), np.float16), np.empty((n, 8), np.uint8), np.empty((n, 8), np.uint8))
        self.F, self.Y, self.M = F[:n], Y[:n], M[:n]
        self.off = []; self.len = []; o = 0
        for s in sorted(songs, key=lambda s: s["start"]):          # sequential disk order
            g, l = s["start"], s["len"]
            self.F[o:o+l] = read(fs[0], g, l); self.Y[o:o+l] = read(fs[1], g, l); self.M[o:o+l] = read(fs[2], g, l)
            self.off.append(o); self.len.append(l); o += l
        for h in fs: h[0].close()
        self.p = np.array(self.len, np.float64); self.p /= self.p.sum()
    def crop(self, rng):
        i = int(rng.choice(len(self.len), p=self.p)); l = self.len[i]; st = int(rng.integers(0, max(1, l - L)))
        s0 = self.off[i] + st; k = min(l, st + L) - st
        x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
        x[:k] = self.F[s0:s0+k]; y[:k] = self.Y[s0:s0+k] * 0.5; mk[:k] = self.M[s0:s0+k]
        return x, y, mk

class Rotating:
    """A bank of `hours` of randomly drawn songs, replaced every `period` instrument batches; the next one is read from disk in a background thread
    (explicit file reads, not mmap) while the current one is in use, so at most two shards are in RAM."""
    def __init__(self, name, src, songs, d, hours, stream):
        self.name, self.src, self.songs, self.d, self.hours, self.stream = name, src, songs, d, hours, stream
        cap = int(hours * 360000)
        self.bufs = [(np.empty((cap, 84), np.float16), np.empty((cap, 8), np.uint8), np.empty((cap, 8), np.uint8)) for _ in range(2)]
        self.k = -1; self.cur = None; self.th = None; self.res = None; self.nk = None; self.info = []
    def _make(self, k):
        rng = rng_for(self.stream, k); order = rng.permutation(len(self.songs)); pick, fr = [], 0
        for j in order:
            if fr + self.songs[j]["len"] > self.hours * 360000: continue
            pick.append(self.songs[j]); fr += self.songs[j]["len"]
        t = time.time(); b = Bank(self.src, pick, self.d, self.bufs[k % 2]); b.sec = time.time() - t; b.n = len(pick); return b
    def _start(self, k):
        self.nk = k; self.res = None
        def work(): self.res = self._make(k)
        self.th = threading.Thread(target=work, daemon=True); self.th.start()
    def bank(self, k):
        if k == self.k: return self.cur
        if self.nk != k: self._start(k)
        t = time.time(); self.th.join(); wait = time.time() - t
        self.cur, self.k = self.res, k; self.res = None
        rec = {"bank": self.name, "shard": k, "songs": self.cur.n, "hours": round(len(self.cur.F) / 360000, 2), "load_sec": round(self.cur.sec, 1), "wait_sec": round(wait, 2)}
        self.info.append(rec); log(f"{rec} maxrss {rss():.2f} GB"); self._start(k + 1)
        return self.cur

if use_inst:
    ic = ICache(); sf = SFull()
    egmd_songs = [s for s in ic.train if s["source"] == "egmd" and s["cond"] in ("sep", "clean")]   # star dropped (covered by SFull)
    sf_train = [s for s in sf.train if s["cond"] == "sep"]
    log(f"ICache egmd train (sep+clean): {len(egmd_songs)} songs {sum(s['len'] for s in egmd_songs)/360000:.2f} h; SFull train {len(sf_train)} songs "
        f"{sum(s['len'] for s in sf_train)/360000:.1f} h; shards {a.shard_hours} h each, rotate every {a.shard_ib} instrument batches ({2*a.shard_ib} steps)")
    R_SF = Rotating("sfull", sf, sf_train, "/Volumes/maxone/chartgen/instruments/sfull", a.shard_hours, 3)
    R_EG = Rotating("egmd", ic, egmd_songs, "/Volumes/maxone/chartgen/instruments/icache", a.shard_hours, 6)

def aug_inst(x, rng):
    """x [B,T,84] log10(1+filtered magnitude) features. Work in the linear magnitude domain m = 10^x - 1 (zero padding stays zero), apply a per-crop
    gain curve in dB over the 84 log-spaced bands = overall level U(-6,6) + linear spectral tilt (total slope over the band range U(-6,6), i.e. +-3 dB at the
    two ends) + smooth band-wise gain (7 knots, each U(-3,3) dB, linearly interpolated over bands), then x' = log10(1 + m * 10^(gain/20))."""
    B = x.shape[0]; ax = np.linspace(-0.5, 0.5, 84)
    g = np.zeros((B, 84), np.float32)
    for b in range(B):
        knots = rng.uniform(-3, 3, 7)
        g[b] = rng.uniform(-6, 6) + rng.uniform(-6, 6) * ax + np.interp(np.linspace(0, 6, 84), np.arange(7), knots)
    gl = torch.from_numpy(10 ** (g / 20))[:, None, :]
    return torch.log10(1 + (torch.pow(10.0, x) - 1).clamp(min=0) * gl)

def inst_batch(jb):
    k = jb // a.shard_ib; bs, be = R_SF.bank(k), R_EG.bank(k)
    rng = rng_for(1, jb); parts = [bs.crop(rng) for _ in range(8)] + [be.crop(rng) for _ in range(8)]
    x, y, mk = pack(*zip(*parts))
    if V == "full_aug": x = aug_inst(x, rng_for(4, jb))
    return x, y, mk

with gpu_slot(log):
    torch.manual_seed(SEED)
    m, ck = load(a.start, dev)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    step0, curve, t_prev = 0, [], 0.0
    rp = OUT + f"{NAME}.resume.pt"
    if os.path.exists(rp):
        r = torch.load(rp, map_location="cpu", weights_only=False)
        if (r["variant"], r["seed"], r["steps"]) == (V, SEED, a.steps):
            m.load_state_dict(r["state_dict"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
            step0, curve, t_prev = r["step"], r["curve"], r["elapsed"]; log(f"resumed from step {step0}")
    run = {"chart": [0.0, 0], "inst": [0.0, 0]}; t0 = time.time() - t_prev; tw = time.time(); sw = step0; data_t = 0.0
    for step in range(step0 + 1, a.steps + 1):
        m.train(); td = time.time()
        is_inst = use_inst and step % 2 == 0
        if is_inst:
            jb = step // 2 - 1; x, y, mk = inst_batch(jb); x = spec_augment(x, rng_for(5, jb)).to(dev); mc, mt = False, True
        else:
            ci = (step - 1) // 2 if use_inst else step - 1
            x, y, mk = chart_batch(ci); x = spec_augment(x, rng_for(2, ci)).to(dev); mc = mt = use_inst
        y, mk = y.to(dev), mk.to(dev); data_t += time.time() - td
        loss = loss_fn(m(x), y, mk, merge_cym=mc, merge_tom=mt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        k = "inst" if is_inst else "chart"; run[k][0] += loss.item(); run[k][1] += 1
        if step % 250 == 0 or step == a.steps:
            now = time.time()
            rec = {"step": step, "sec": round(now - t0), "sps": round((step - sw) / (now - tw), 2), "maxrss_gb": round(rss(), 2), "data_frac": round(data_t / (now - tw), 3),
                   **{f"{k}_loss": round(v[0] / max(1, v[1]), 4) for k, v in run.items() if v[1]}}
            curve.append(rec); log(json.dumps(rec)); run = {"chart": [0.0, 0], "inst": [0.0, 0]}; tw = now; sw = step; data_t = 0.0
        if step % a.ckpt_every == 0 and step < a.steps:
            atomic_save({"state_dict": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "curve": curve,
                         "elapsed": time.time() - t0, "variant": V, "seed": SEED, "steps": a.steps}, Path(rp))
    el = time.time() - t0; sps = a.steps / el
    meta = {"variant": V, "seed": SEED, "steps": a.steps, "start": a.start, "curve": curve, "steps_per_sec_overall": sps, "total_sec": el,
            "shards": (R_SF.info + R_EG.info) if use_inst else None, "maxrss_gb": rss(), "args": vars(a),
            "sfull_train_songs": len(sf_train) if use_inst else None}
    atomic_save({"state_dict": m.state_dict(), **meta}, Path(OUT + f"{NAME}.pt"))
    json.dump(meta, open(OUT + f"train_{NAME}.json", "w"), indent=1)
    if os.path.exists(rp): os.remove(rp)
    log(f"done {a.steps} steps, {sps:.2f} steps/s, maxrss {rss():.2f} GB")
