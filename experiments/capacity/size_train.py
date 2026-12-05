"""Model-size sweep trainer. Usage (resumable, runs one segment of <= --max_min minutes under the training lock):
  CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2 uv run python experiments/capacity/size_train.py --w 1.0 [--adtof] --seed 0 --steps N
Data: the ifull_train.py chart RAM subset (2,193 songs x one fixed 30 s window, original labels) minus the 60 monitor songs; crops drawn uniformly over songs
 (stateless rng keyed by (seed, step): the data order and spec-augment draws of a seed are identical for every size). Recipe as big_run/sft.py:
 AdamW lr 3e-4 wd 1e-4, 200-step warmup + cosine to 0 at --steps, batch 16 x 400, spec_augment, masked_bce (pos_weight 4), grad clip 1.0.
Exit code 3 = segment saved, rerun to continue; 0 = finished.
"""
import fcntl, os
os.makedirs("/Volumes/maxone/chartgen/locks", exist_ok=True)
_lk = open("/Volumes/maxone/chartgen/locks/train.lock", "w")   # flock'd (exclusively, non-blocking poll) only once a GPU slot is in hand; held until exit
import argparse, json, resource, time
from size_common import *
from common import gpu_slot

ap = argparse.ArgumentParser(); ap.add_argument("--w", type=float, required=True); ap.add_argument("--adtof", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--max_min", type=float, default=60); ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--train_eval_every", type=int, default=4000)
ap.add_argument("--ckpt_every", type=int, default=250); ap.add_argument("--bench", type=int, default=0, help="just time N steps (no state saved)")
a = ap.parse_args(); SEED = a.seed
NAME = f"w{a.w:g}{'_adtof' if a.adtof else ''}_s{SEED}"
log = lambda m: print(time.strftime("%H:%M:%S"), NAME, m, flush=True)
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
dev = "mps"
c = get_corpus(); chart60, tune150, monitor = splits(c)
SF = np.load(RELABEL / "sub_feats.npy"); SM = np.load(RELABEL / "sub_mask.npy"); SO = np.load(RELABEL / "sub_offs.npy"); SY = np.load(RELABEL / "sub_y2_O.npy")
mon_set = set(monitor); pool = np.array([i for i in range(len(SO)) if i not in mon_set])
log(f"args {vars(a)}; subset {len(SO)} songs, training pool {len(pool)} songs (60 monitor excluded); maxrss {rss():.2f}")
MON = load_full(c, monitor); TR60 = load_full(c, chart60)

def batch(step):
    rng = np.random.default_rng([SEED, 0, step]); xs, ys, ms = [], [], []
    for _ in range(BATCH):
        o, l = SO[int(pool[int(rng.integers(len(pool)))])]; s = o + int(rng.integers(0, max(1, l - L))); e = min(s + L, o + l)
        x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
        x[:e-s] = SF[s:e]; y[:e-s] = SY[s:e] * 0.5; mk[:e-s] = SM[s:e]; xs.append(x); ys.append(y); ms.append(mk)
    x = spec_augment(torch.from_numpy(np.stack(xs)), np.random.default_rng([SEED, 2, step]))
    return x, torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))

def main_body():
    torch.manual_seed(SEED); m = build(a.w, a.adtof).to(dev)
    log(f"params {n_params(m)}")
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    rp = OUT / f"{NAME}.resume.pt"; step0, curve, el0 = 0, [], 0.0
    if rp.exists() and not a.bench:
        r = torch.load(rp, map_location="cpu", weights_only=False)
        if r["steps"] == a.steps:
            m.load_state_dict(r["state_dict"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"]); step0, curve, el0 = r["step"], r["curve"], r["elapsed"]
            log(f"resumed from step {step0}")
    run, nrun, tw, sw = 0.0, 0, time.time(), step0; seg0 = time.time()
    def save_state(step):
        atomic_save({"state_dict": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step, "curve": curve,
                     "elapsed": el0 + time.time() - seg0, "steps": a.steps, "w": a.w, "adtof": a.adtof, "seed": SEED}, rp)
    nsteps = a.bench or a.steps
    for step in range(step0 + 1, nsteps + 1):
        m.train(); torch.manual_seed(SEED * 10**7 + step)
        x, y, mk = batch(step - 1); x, y, mk = x.to(dev), y.to(dev), mk.to(dev)
        loss = masked_bce(m(x), y, mk); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step()
        run += loss.item(); nrun += 1
        if step % 250 == 0 or step == nsteps:
            now = time.time(); rec = {"step": step, "train_loss": run / nrun, "sps_train_only": (step - sw) / (now - tw), "lr": sched.get_last_lr()[0]}
            if not a.bench and (step % a.eval_every == 0 or step == a.steps):
                te = time.time(); rec["monitor_loss"], _ = loss_on(m, MON, dev)
                if step % a.train_eval_every == 0 or step == a.steps: rec["train60_loss"], _ = loss_on(m, TR60, dev)
                rec["eval_sec"] = time.time() - te
            curve.append(rec); log(json.dumps(rec) + f" maxrss {rss():.2f}"); run, nrun, tw, sw = 0.0, 0, time.time(), step
        if not a.bench and step % a.ckpt_every == 0 and step < a.steps:
            save_state(step)
            if (time.time() - seg0) / 60 > a.max_min:
                log(f"segment limit reached at step {step}; saved, exiting to release the lock"); sys.exit(3)
    if a.bench: sys.exit(0)
    el = el0 + time.time() - seg0
    meta = {"w": a.w, "adtof": a.adtof, "seed": SEED, "steps": a.steps, "params": n_params(m), "curve": curve, "train_seconds_incl_eval": el, "args": vars(a)}
    atomic_save({"state_dict": m.state_dict(), **meta}, OUT / f"{NAME}.pt"); json.dump(meta, open(OUT / f"train_{NAME}.json", "w"), indent=1)
    if rp.exists(): rp.unlink()
    log(f"done {a.steps} steps"); sys.exit(0)


# acquire GPU slot FIRST, then the training lock without blocking; if the lock is busy, give the slot back and retry (never idle while holding either)
t0 = time.time(); warned = False
while True:
    with gpu_slot(log):
        try:
            fcntl.flock(_lk, fcntl.LOCK_EX | fcntl.LOCK_NB); got = True
        except BlockingIOError:
            got = False
        if got:
            log(f"holding train lock + GPU slot (waited {time.time() - t0:.0f}s)")
            main_body()      # exits the process (code 0 done / 3 segment saved) -> lock released
    if not got and not warned: log("train lock busy (another training running); polling every 15 s"); warned = True
    time.sleep(15)
