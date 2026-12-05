"""CUDA port of experiments/capacity/fit_train.py: train on ONLY the 20 selected whole songs, dump full-song probabilities on the same songs
(scored locally by fit_score_aws.py with the unchanged fit_common.report). Same recipe and same stateless batch draws per (seed, variant, step):
batch 16 x 400-frame crops (songs drawn proportional to length), masked BCE pos_weight 4, AdamW wd 1e-4, warmup 100 + cosine to 5% of peak lr,
grad clip 1, no spec-augment. Variants as fit_common.make_model; D takes --wmul (local D = 2).
  python train_fit_aws.py D --wmul 4 --tag 4 --steps 6000 --lr 5e-4 --data .../fit --out .../fit"""
import argparse
from aws_common import *

ap = argparse.ArgumentParser(); ap.add_argument("variant", choices=list("ABCDE"))
ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--eval_every", type=int, default=300)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default=""); ap.add_argument("--wmul", type=int, default=2)
ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--dev", default="cuda"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--amp", action="store_true")
a = ap.parse_args(); V = a.variant; NAME = f"{V}{a.tag}"; dev = a.dev; setup_cuda(dev); L = 400
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True); D = a.data
log = lambda m: print(time.strftime("%H:%M:%S"), "fit", NAME, m, flush=True)
songs = load_pack(f"{D}/egmd") if V == "E" else load_pack(f"{D}/chart", mix=(V == "C"))
X = [s[0].astype(np.float32) for s in songs]; Y = [s[1] for s in songs]; M = [s[2] for s in songs]
lens = np.array([len(x) for x in X], np.float64); P = lens / lens.sum()
log(f"args {vars(a)}; {len(songs)} songs, {int(lens.sum())} frames")

def make_model():
    sd = lambda: torch.load(f"{D}/sft_big_state.pt", map_location="cpu")
    if V in ("A", "E"):
        m = DrumPolicy(adtof_init=False); m.load_state_dict(sd()); return m
    if V == "B":
        return DrumPolicy(adtof_init=True)
    if V == "C":
        m1 = DrumPolicy(adtof_init=False); m1.load_state_dict(sd())
        m = Net(in_ch=2)
        m.gru_layers = m1.gru_layers; m.head = m1.head
        for i in range(1, len(m1.cnn_blocks)): m.cnn_blocks[i] = m1.cnn_blocks[i]
        old = m1.cnn_blocks[0][0]; new = m.cnn_blocks[0][0]
        with torch.no_grad():
            new.weight.zero_(); new.weight[:, 0] = old.weight[:, 0]; new.bias.copy_(old.bias)
        for i, layer in enumerate(m1.cnn_blocks[0]):
            if i != 0: m.cnn_blocks[0][i] = layer
        return m
    k = a.wmul
    return Net(in_ch=1, filters=(32 * k, 64 * k), gru=(60 * k,) * 3)

def batch(step, n=16):
    rng = np.random.default_rng([a.seed, ord(V), step]); xs, ys, ms = [], [], []
    for _ in range(n):
        i = int(rng.choice(len(songs), p=P)); l = len(X[i]); st = int(rng.integers(0, max(1, l - L))); e = min(l, st + L)
        x = np.zeros((L,) + X[i].shape[1:], np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
        x[:e - st] = X[i][st:e]; y[:e - st] = Y[i][st:e]; mk[:e - st] = M[i][st:e]; xs.append(x); ys.append(y); ms.append(mk)
    return tuple(torch.from_numpy(np.stack(z)) for z in (xs, ys, ms))

@torch.no_grad()
def predict_x(model, x, chunk=6000, overlap=200):
    model.eval(); T = x.shape[0]; out = np.zeros((T, N_CLASSES), np.float32); s = 0
    while s < T:
        a_, b_ = max(0, s - overlap), min(T, s + chunk + overlap)
        p = torch.sigmoid(model(torch.from_numpy(x[a_:b_]).unsqueeze(0).to(dev)))[0].float().cpu().numpy()
        out[s: min(T, s + chunk)] = p[s - a_: s - a_ + min(chunk, T - s)]; s += chunk
    return out

torch.manual_seed(a.seed); m = make_model().to(dev); log(f"params {n_params(m)}")
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps)))))
scaler = torch.amp.GradScaler("cuda", enabled=a.amp)
step, curve, run, nrun, t0 = 0, [], 0.0, 0, time.time()
while step < a.steps:
    m.train(); x, y, mk = batch(step)
    with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp): z = m(x.to(dev))
    loss = masked_bce(z, y.to(dev), mk.to(dev))
    opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); scaler.step(opt); scaler.update(); sched.step()
    run += loss.item(); nrun += 1; step += 1
    if step % a.eval_every == 0 or step == a.steps:
        preds = [predict_x(m, x) for x in (X[:2] if a.quick else X)]
        if step == a.steps: np.savez_compressed(OUT / f"{NAME}.probs_final.npz", **{f"p{i}": p.astype(np.float16) for i, p in enumerate(preds)})
        else: np.savez_compressed(OUT / f"{NAME}.probs_step{step}.npz", **{f"p{i}": np.round(p * 255).astype(np.uint8) for i, p in enumerate(preds)})   # curve points: 8-bit
        curve.append({"step": step, "loss": run / nrun, "lr": sched.get_last_lr()[0], "sec": time.time() - t0})
        log(json.dumps(curve[-1])); run, nrun = 0.0, 0
        json.dump({"name": NAME, "variant": V, "args": vars(a), "params": n_params(m), "curve": curve, "n_frames": int(lens.sum())}, open(OUT / f"{NAME}.train.json", "w"))
torch.save(m.state_dict(), OUT / f"{NAME}.final.pt")
log(f"DONE {a.steps} steps in {time.time() - t0:.0f}s")
