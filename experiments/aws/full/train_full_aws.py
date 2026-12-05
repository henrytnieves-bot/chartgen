"""Train on the WHOLE of every train song of the cache written by build_cache_cloud.py (cloud GPU; one process per GPU; --dev cpu for tests).
Recipe = experiments/aws/train_size_aws.py: AdamW lr 3e-4 wd 1e-4, 200-step warmup + cosine to 0 at --steps, batch 16 x 400 frames, spec_augment,
masked BCE pos_weight 4 (fp32 loss), grad clip 1, optional --amp fp16 autocast for the forward pass, TF32. Crops are sampled like Corpus.random_crops
(uniform train song, uniform start in [0, max(1, len-L))) with a stateless RNG keyed by (seed, step): the batches are identical for every model variant
trained on the same song list. Eval every --eval_every steps (and at step 0 / the end): masked BCE (pos_weight 4) over the full songs of a fixed subset of val200
(eval mode, fp32) -> stdout + curve_<name>.json.  Outputs in --out: <name>.pt, <name>_step<k>.pt (k = steps//2), curve_<name>.json, train_<name>.json, probs_<name>.npz
  probs_<name>.npz keys: s_<md5> (float16 [T,8] sigmoid probabilities) for every val31 / val200 / tune60 song; mdb::<track> and enst::<track> for the real-recording
  tracks when --evaldir (default $EVALDIR) holds mdb_x.npy mdb_offs.npy enst_x.npy enst_offs.npy names.json (make_evalpack.py).
  python train_full_aws.py --cache /opt/ml/input/data/cache --out /opt/ml/checkpoints/run --name w4_widen --init widen-adtof --w 4 --steps 60000 --amp"""
import argparse, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))   # local runs: experiments/aws (aws_common, widen); in the cloud they sit next to this file
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from aws_common import *          # stubs librosa/pretty_midi, imports torch, DrumPolicy, SizedPolicy, spec_augment, masked_bce, logits_full, loss_on, atomic_save, setup_cuda
from widen import widen

ap = argparse.ArgumentParser()
ap.add_argument("--cache", default=os.environ.get("CACHE_DIR")); ap.add_argument("--out", default=os.environ.get("OUT", "."))
ap.add_argument("--init", choices=["adtof", "widen-adtof", "scratch"], required=True); ap.add_argument("--w", type=int, choices=[1, 2, 4], required=True)
ap.add_argument("--origin", choices=["all", "old"], default="all"); ap.add_argument("--steps", type=int, required=True); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--name", required=True); ap.add_argument("--eval_every", type=int, default=2500); ap.add_argument("--eval_n", type=int, default=60)
ap.add_argument("--evaldir", default=os.environ.get("EVALDIR")); ap.add_argument("--dev", default="cuda"); ap.add_argument("--amp", action="store_true")
ap.add_argument("--quick", action="store_true", help="smoke test: 3 eval songs, 3 songs/tracks per probs set")
ap.add_argument("--probs_limit", type=int, default=0); ap.add_argument("--batch", type=int, default=16); ap.add_argument("--crop", type=int, default=400)
ap.add_argument("--chunk", type=int, default=6000, help="frames per forward chunk in eval/probs (lower for CPU tests of wide models)"); ap.add_argument("--threads", type=int, default=0); ap.add_argument("--workers", type=int, default=3)
a = ap.parse_args(); SEED, dev, NAME = a.seed, a.dev, a.name; L, BATCH = a.crop, a.batch
if a.quick: a.eval_n = min(a.eval_n, 3); a.probs_limit = a.probs_limit or 3
if a.threads: torch.set_num_threads(a.threads)
if a.init == "adtof": assert a.w == 1, "--init adtof is only valid for --w 1"
if a.init == "widen-adtof": assert a.w > 1, "--init widen-adtof needs --w 2 or 4"
setup_cuda(dev); amp = a.amp and dev == "cuda"
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); C = Path(a.cache)
log = lambda m: print(time.strftime("%H:%M:%S"), NAME, m, flush=True)

songs = json.load(open(C / "songs.json")); FE = np.load(C / "feats.npy", mmap_mode="r"); Y2 = np.load(C / "y2.npy", mmap_mode="r"); MK = np.load(C / "mask.npy", mmap_mode="r")
train = sorted((s for s in songs if s["split"] == "train" and (a.origin == "all" or s["origin"] == "old")), key=lambda s: s["md5"])
v200 = sorted((s for s in songs if s["split"] == "val200"), key=lambda s: s["md5"])
mon = [v200[i] for i in sorted(np.random.default_rng(0).permutation(len(v200))[:a.eval_n].tolist())]
log(f"args {vars(a)}; train songs {len(train)} ({sum(s['len'] for s in train)} frames); monitor {len(mon)} of {len(v200)} val200 songs")
assert train and mon

def full(s): o, l = s["start"], s["len"]; return (np.asarray(FE[o:o + l]), np.asarray(Y2[o:o + l]).astype(np.float32) * 0.5, np.asarray(MK[o:o + l]).astype(np.float32))
MON = [full(s) for s in mon]

def batch(step):
    rng = np.random.default_rng([SEED, 0, step]); xs, ys, ms = [], [], []
    for _ in range(BATCH):
        s = train[int(rng.integers(len(train)))]; st = int(rng.integers(0, max(1, s["len"] - L))); e = min(st + L, s["len"]); g0, n = s["start"] + st, e - st
        x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
        x[:n] = FE[g0:g0 + n]; y[:n] = Y2[g0:g0 + n] * 0.5; mk[:n] = MK[g0:g0 + n]; xs.append(x); ys.append(y); ms.append(mk)
    x = spec_augment(torch.from_numpy(np.stack(xs)), np.random.default_rng([SEED, 2, step]))
    return x, torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))

# ---------------------------------------------------------------- model
torch.manual_seed(SEED); widen_check = None
if a.init == "adtof": m = DrumPolicy(adtof_init=True)
elif a.init == "scratch": m = DrumPolicy(adtof_init=False) if a.w == 1 else SizedPolicy(float(a.w))
else:
    small = DrumPolicy(adtof_init=True); m = widen(small, SizedPolicy(float(a.w))); small.eval(); m.eval()
    gx = torch.Generator().manual_seed(123); x = torch.randn(2, 300, 84, generator=gx) * 0.5 + 0.3
    with torch.no_grad(): widen_check = float((small(x) - m(x)).abs().max())
    log(f"widen-adtof check: max |logit difference| 1x vs {a.w}x (eval mode, random batch) = {widen_check:.3e}")
    assert widen_check < 1e-4, f"widened model does not reproduce the 1x logits ({widen_check})"
    del small
m = m.to(dev); NPAR = n_params(m); log(f"params {NPAR}")
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
scaler = torch.amp.GradScaler("cuda", enabled=amp)
GPU = torch.cuda.get_device_name(0) if dev == "cuda" and torch.cuda.is_available() else "cpu"
curve = []; t0 = time.time()
def meta(step): return {"w": a.w, "init": a.init, "origin": a.origin, "seed": SEED, "steps": a.steps, "step": step, "params": NPAR, "curve": curve, "args": vars(a),
                        "widen_check_max_abs": widen_check, "torch": torch.__version__, "gpu": GPU, "n_train_songs": len(train), "train_seconds_incl_eval": time.time() - t0}
def save(p, step): atomic_save({"state_dict": {k: v.detach().cpu() for k, v in m.state_dict().items()}, **meta(step)}, p)
def monitor_loss():       # masked BCE (pos_weight 4) over the full monitor songs, eval mode, fp32 (same value as aws_common.loss_on)
    pw = torch.full((N_CLASSES,), 4.0); num = den = 0.0
    for x, y, mk in MON:
        z = torch.from_numpy(logits_full(m, x, dev, chunk=a.chunk))
        l = F.binary_cross_entropy_with_logits(z, torch.from_numpy(y), pos_weight=pw, reduction="none")
        num += float((l * torch.from_numpy(mk)).sum()); den += float(mk.sum())
    return num / max(den, 1)
def do_eval(step, rec):
    te = time.time(); rec["monitor_loss"] = monitor_loss(); rec["eval_sec"] = time.time() - te

# ---------------------------------------------------------------- train
ex = ThreadPoolExecutor(a.workers); fut = deque(); nxt = 1
def prefetch(upto):
    global nxt
    while nxt <= min(upto, a.steps): fut.append(ex.submit(batch, nxt - 1)); nxt += 1
rec = {"step": 0}; do_eval(0, rec); curve.append(rec); log(json.dumps(rec))
run, nrun, tw, sw = 0.0, 0, time.time(), 0; snap = a.steps // 2
for step in range(1, a.steps + 1):
    prefetch(step + 8); x, y, mk = fut.popleft().result()
    m.train(); torch.manual_seed(SEED * 10**7 + step); x, y, mk = x.to(dev), y.to(dev), mk.to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp): z = m(x)
    loss = masked_bce(z, y, mk); opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
    run += loss.item(); nrun += 1
    if step % 250 == 0 or step == a.steps or step % a.eval_every == 0:
        now = time.time(); rec = {"step": step, "train_loss": run / nrun, "sps_train_only": (step - sw) / (now - tw), "lr": sched.get_last_lr()[0]}
        if step % a.eval_every == 0 or step == a.steps: do_eval(step, rec)
        curve.append(rec); log(json.dumps(rec)); run, nrun, tw, sw = 0.0, 0, time.time(), step
        json.dump({"name": NAME, "curve": curve}, open(OUT / f"curve_{NAME}.json", "w"))
    if step == snap and step < a.steps: save(OUT / f"{NAME}_step{step}.pt", step)
save(OUT / f"{NAME}.pt", a.steps); json.dump({k: v for k, v in meta(a.steps).items()}, open(OUT / f"train_{NAME}.json", "w"), indent=1)
log(f"done {a.steps} steps in {time.time() - t0:.0f}s")

# ---------------------------------------------------------------- probabilities for the local scorer
te = time.time(); P = {}; lim = a.probs_limit or None
sig = lambda z: (1.0 / (1.0 + np.exp(-z))).astype(np.float16)
for sp in ("val31", "val200", "tune60"):
    for s in [s for s in songs if s["split"] == sp][:lim]: P["s_" + s["md5"]] = sig(logits_full(m, np.asarray(FE[s["start"]:s["start"] + s["len"]]), dev, chunk=a.chunk))
if a.evaldir and os.path.exists(f"{a.evaldir}/names.json"):
    nm = json.load(open(f"{a.evaldir}/names.json"))
    for k in ("mdb", "enst"):
        x = np.load(f"{a.evaldir}/{k}_x.npy", mmap_mode="r"); offs = np.load(f"{a.evaldir}/{k}_offs.npy")
        for n_, (o, l) in list(zip(nm[k], offs))[:lim]: P[f"{k}::{n_}"] = sig(logits_full(m, np.asarray(x[o:o + l]), dev, chunk=a.chunk))
else: log("no EVALDIR: MDB/ENST probabilities skipped")
np.savez_compressed(OUT / f"probs_{NAME}.npz", **P); log(f"probabilities written ({len(P)} items, {time.time() - te:.0f}s)")
