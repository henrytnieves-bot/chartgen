"""Fit test: train on ONLY 20 whole songs, score on the same songs. Usage:
CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2 uv run python experiments/capacity/fit_train.py A --steps 6000 --lr 5e-4
Recipe: batch 16 x 400-frame random crops (songs drawn proportional to length), masked BCE pos_weight 4 (as sft_big), AdamW wd 1e-4,
warmup 100 steps + cosine to 5% of peak lr, grad clip 1, NO spec-augment, model dropout (Dropout2d 0.3) left as built.
Eval (eval mode, full songs, thresholds re-tuned on the 20 songs) every --eval_every steps. Stateless rng keyed (variant, step): exact resume."""
import argparse, fcntl, os, sys, time
os.makedirs("/Volumes/maxone/chartgen/locks", exist_ok=True)
_lk = open("/Volumes/maxone/chartgen/locks/train.lock", "w")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity")
import json, math
import numpy as np, torch
from common import gpu_slot
from fit_common import *
from icache import ICache

ap = argparse.ArgumentParser(); ap.add_argument("variant", choices=list("ABCDE"))
ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--eval_every", type=int, default=250); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--seg_min", type=float, default=75.0, help="release the training lock after this many minutes")
ap.add_argument("--tag", default="")
a = ap.parse_args(); V = a.variant; NAME = f"{V}{a.tag}"
dev = "mps"; sel = json.load(open(SEL))
logf = open(f"{OUT}/{NAME}.log", "a", buffering=1)
def log(m):
    s = f"{time.strftime('%H:%M:%S')} {NAME} {m}"; print(s, flush=True); logf.write(s + "\n")
log(f"args {vars(a)}")

# ---- data (all in RAM)
if V == "E":
    src = ICache(); songs = [src.train[d["idx"]] for d in sel["egmd"]]
    X = [src.song_feats(s) for s in songs]; refs = [src.ref(s) for s in songs]
else:
    src = Corpus(); songs = [src.train[d["idx"]] for d in sel["chart"]]
    X = [src.song_feats(s) for s in songs]; refs = [src.ref(s) for s in songs]
    if V == "C":
        X = [np.stack([x, np.load(f"{OUT}/mix_feats/{s['md5']}.npy").astype(np.float32)], 1) for x, s in zip(X, songs)]
Y = [np.asarray(src.y2[s["start"]:s["start"] + s["len"]], np.float32) * 0.5 for s in songs]
M = [np.asarray(src.mask[s["start"]:s["start"] + s["len"]], np.float32) for s in songs]
lens = np.array([s["len"] for s in songs], np.float64); P = lens / lens.sum()
log(f"{len(songs)} songs, {int(lens.sum())} frames, {sum(len(r.times) for r in refs)} ref notes")

def batch(step, n=16):
    rng = np.random.default_rng([a.seed, ord(V), step]); xs, ys, ms = [], [], []
    for _ in range(n):
        i = int(rng.choice(len(songs), p=P)); l = len(X[i]); st = int(rng.integers(0, max(1, l - L))); e = min(l, st + L)
        x = np.zeros((L,) + X[i].shape[1:], np.float32); y = np.zeros((L, 8), np.float32); m = np.zeros((L, 8), np.float32)
        x[:e - st] = X[i][st:e]; y[:e - st] = Y[i][st:e]; m[:e - st] = M[i][st:e]; xs.append(x); ys.append(y); ms.append(m)
    return tuple(torch.from_numpy(np.stack(z)) for z in (xs, ys, ms))

torch.manual_seed(a.seed)
m = make_model(V, dev)
log(f"params {sum(p.numel() for p in m.parameters())}")
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
step, curve, rp = 0, [], f"{OUT}/{NAME}.resume.pt"
if os.path.exists(rp):
    r = torch.load(rp, map_location="cpu", weights_only=False)
    m.load_state_dict(r["m"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"]); step, curve = r["step"], r["curve"]; log(f"resumed at {step}")

def evaluate():
    preds = [(predict_x(m, x, dev), r) for x, r in zip(X, refs)]
    return report(preds), preds

def run_segment():
    global step
    t0 = time.time(); run, nrun = 0.0, 0
    while step < a.steps:
        m.train(); x, y, mk = batch(step)
        loss = masked_bce(m(x.to(dev)), y.to(dev), mk.to(dev))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        run += loss.item(); nrun += 1; step += 1
        if step % a.eval_every == 0 or step == a.steps:
            te = time.time(); r, _ = evaluate()
            curve.append({"step": step, "f1": r["f1"], "lane_f1": r["lane_f1"], "loss": run / nrun, "per_class": r["per_class"]})
            log(f"step {step} loss {run/nrun:.4f} F1 {r['f1']:.4f} lane {r['lane_f1']:.4f} {r['per_class']} lr {sched.get_last_lr()[0]:.1e} "
                f"({time.time()-t0:.0f}s seg, eval {time.time()-te:.0f}s)"); run, nrun = 0.0, 0
            torch.save({"m": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "curve": curve}, rp + ".tmp"); os.replace(rp + ".tmp", rp)
            if (time.time() - t0) / 60 > a.seg_min and step < a.steps: return

while step < a.steps:
    fcntl.flock(_lk, fcntl.LOCK_EX); log("holding train lock")
    with gpu_slot(log): run_segment()
    fcntl.flock(_lk, fcntl.LOCK_UN)
    if step < a.steps: log("released lock between segments"); time.sleep(30)

fcntl.flock(_lk, fcntl.LOCK_EX)
with gpu_slot(log):
    r, preds = evaluate()
fcntl.flock(_lk, fcntl.LOCK_UN)
f1s = [c["f1"] for c in curve]; fin = f1s[-1]; best = max(f1s)
plateau = next(c["step"] for c in curve if c["f1"] >= best - 0.005)
r.update(variant=V, steps=a.steps, lr=a.lr, final_f1=fin, best_curve_f1=best, plateau_step_within_0p005_of_best=plateau, curve=curve,
         n_songs=len(songs), n_frames=int(lens.sum()), params=sum(p.numel() for p in m.parameters()))
json.dump(r, open(f"{OUT}/{NAME}.result.json", "w"), indent=1)
np.savez_compressed(f"{OUT}/{NAME}.probs.npz", **{f"p{i}": p.astype(np.float16) for i, (p, _) in enumerate(preds)})
torch.save(m.state_dict(), f"{OUT}/{NAME}.final.pt")
log(f"DONE final F1 {fin:.4f} best {best:.4f} plateau@{plateau} P {r['precision']:.3f} R {r['recall']:.3f} per_class {r['per_class']} missed {r['missed']} added {r['added']}")
