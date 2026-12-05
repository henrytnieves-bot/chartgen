"""CUDA port of experiments/capacity/size_train.py (same data, same stateless batch/augment draws per (seed, step), same recipe:
AdamW lr 3e-4 wd 1e-4, 200-step warmup + cosine to 0 at --steps, batch 16 x 400, spec_augment, masked BCE pos_weight 4, grad clip 1.0).
Differences: device cuda (TF32 on), no lock / segments, extra checkpoints every --snap steps. Output <name>.pt has the keys size_eval.py reads.
  python train_size_aws.py --w 4 --seed 0 --steps 30000 --data /opt/ml/input/data/data/size --out /opt/ml/checkpoints/size"""
import argparse
from aws_common import *

ap = argparse.ArgumentParser(); ap.add_argument("--w", type=float, required=True); ap.add_argument("--adtof", action="store_true")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, required=True)
ap.add_argument("--eval_every", type=int, default=500); ap.add_argument("--train_eval_every", type=int, default=5000); ap.add_argument("--snap", type=int, default=10000)
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dev", default="cuda"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--amp", action="store_true", help="fp16 autocast for the training forward pass (loss, eval and saved weights stay fp32)")
a = ap.parse_args(); SEED = a.seed; dev = a.dev; setup_cuda(dev); L = 400; BATCH = 16
NAME = f"w{a.w:g}{'_adtof' if a.adtof else ''}_s{SEED}"
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); D = a.data
log = lambda m: print(time.strftime("%H:%M:%S"), NAME, m, flush=True)
SF = np.load(f"{D}/sub_feats.npy", mmap_mode="r"); SM = np.load(f"{D}/sub_mask.npy"); SO = np.load(f"{D}/sub_offs.npy"); SY = np.load(f"{D}/sub_y2_O.npy")
monitor = np.load(f"{D}/monitor_idx.npy").tolist(); mon_set = set(monitor); pool = np.array([i for i in range(len(SO)) if i not in mon_set])
MON = load_pack(f"{D}/mon"); TR60 = load_pack(f"{D}/tr60")
if a.quick: MON, TR60 = MON[:2], TR60[:1]
log(f"args {vars(a)}; subset {len(SO)} songs, training pool {len(pool)} (60 monitor excluded); monitor {len(MON)} tr60 {len(TR60)}")

def batch(step):
    rng = np.random.default_rng([SEED, 0, step]); xs, ys, ms = [], [], []
    for _ in range(BATCH):
        o, l = SO[int(pool[int(rng.integers(len(pool)))])]; s = o + int(rng.integers(0, max(1, l - L))); e = min(s + L, o + l)
        x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
        x[:e-s] = SF[s:e]; y[:e-s] = SY[s:e] * 0.5; mk[:e-s] = SM[s:e]; xs.append(x); ys.append(y); ms.append(mk)
    x = spec_augment(torch.from_numpy(np.stack(xs)), np.random.default_rng([SEED, 2, step]))
    return x, torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))

torch.manual_seed(SEED); m = build(a.w, a.adtof).to(dev)
log(f"params {n_params(m)}")
opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
curve = []; run, nrun, tw, sw = 0.0, 0, time.time(), 0; t0 = time.time()
def meta(step): return {"w": a.w, "adtof": a.adtof, "seed": SEED, "steps": a.steps, "params": n_params(m), "curve": curve,
                        "train_seconds_incl_eval": time.time() - t0, "args": vars(a), "step": step}
for step in range(1, a.steps + 1):
    m.train(); torch.manual_seed(SEED * 10**7 + step)
    x, y, mk = batch(step - 1); x, y, mk = x.to(dev), y.to(dev), mk.to(dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp): z = m(x)
    loss = masked_bce(z, y, mk); opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
    run += loss.item(); nrun += 1
    if step % 250 == 0 or step == a.steps:
        now = time.time(); rec = {"step": step, "train_loss": run / nrun, "sps_train_only": (step - sw) / (now - tw), "lr": sched.get_last_lr()[0]}
        if step % a.eval_every == 0 or step == a.steps:
            te = time.time(); rec["monitor_loss"], _ = loss_on(m, MON, dev)
            if step % a.train_eval_every == 0 or step == a.steps: rec["train60_loss"], _ = loss_on(m, TR60, dev)
            rec["eval_sec"] = time.time() - te
        curve.append(rec); log(json.dumps(rec)); run, nrun, tw, sw = 0.0, 0, time.time(), step
        json.dump({"name": NAME, "curve": curve}, open(OUT / f"curve_{NAME}.json", "w"))
    if step % a.snap == 0 and step < a.steps:
        atomic_save({"state_dict": m.state_dict(), **meta(step)}, OUT / f"{NAME}_step{step}.pt")
mt = meta(a.steps); atomic_save({"state_dict": m.state_dict(), **mt}, OUT / f"{NAME}.pt"); json.dump(mt, open(OUT / f"train_{NAME}.json", "w"), indent=1)
log(f"done {a.steps} steps in {time.time() - t0:.0f}s")
# forward passes for the local scorer (size_score_aws.py): probabilities on the evaluation sets of size_eval.py
E = os.path.join(os.path.dirname(D.rstrip("/")), "eval")
if os.path.exists(f"{E}/val_x.npy"):
    te = time.time(); P = {}
    for nm, pref in (("val", f"{E}/val"), ("tune150", f"{E}/tune150"), ("mdb", f"{E}/mdb"), ("enst", f"{E}/enst"), ("chart60", f"{D}/tr60")):
        x = np.load(f"{pref}_x.npy", mmap_mode="r"); offs = np.load(f"{pref}_offs.npy")
        for i, (o, l) in enumerate(offs[:2] if a.quick else offs):
            z = logits_full(m, np.asarray(x[o:o + l]), dev); P[f"{nm}_{i}"] = (1.0 / (1.0 + np.exp(-z))).astype(np.float16)
    np.savez_compressed(OUT / f"probs_{NAME}.npz", **P); log(f"eval probabilities written ({len(P)} items, {time.time() - te:.0f}s)")
