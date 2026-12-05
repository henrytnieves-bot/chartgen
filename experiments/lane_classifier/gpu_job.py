"""GPU stages for lane_classifier (one process, sequential, resumable):
 1. sft.pt probs on all TRAIN songs  -> exp_dir/probs_sft/<md5>.npy (float16 [T,8]); val copied from base_sft.
 2. Out-of-fold models: two ADTOF-init models, each trained ONLY on one half of the train songs,
    predict the other half of train (+ all val) -> exp_dir/probs_oof/<md5>.npy  (val = mean of the 2 folds).
Usage: uv run python experiments/lane_classifier/gpu_job.py [--smoke]
"""
import math, sys, time
sys.path.insert(0, "experiments")
import numpy as np
import torch
from common import Corpus, exp_dir, gpu_slot, logger, predict, load_val_probs
from chartgen.model import DrumPolicy, load
from chartgen.train_sft import masked_bce, spec_augment

NAME = "lane_classifier"
SMOKE = "--smoke" in sys.argv
STEPS = 5 if SMOKE else int(dict(a.split("=") for a in sys.argv[1:] if "=" in a).get("steps", 1500))
D = exp_dir(NAME)
log = logger(NAME)
c = Corpus()
dev = "mps"


def save_np(p, a):
    tmp = p.with_name(p.stem + ".tmp.npy")
    np.save(tmp, a.astype(np.float16)); tmp.replace(p)


def stage_sft():
    out = D / "probs_sft"; out.mkdir(exist_ok=True)
    vp = load_val_probs("base_sft", c)
    for s, (p, _) in zip(c.val, vp):
        if not (out / f"{s['md5']}.npy").exists():
            save_np(out / f"{s['md5']}.npy", p)
    todo = [s for s in c.train if not (out / f"{s['md5']}.npy").exists()]
    if SMOKE: todo = todo[:2]
    if not todo: return
    m = load("sft.pt", dev)[0]
    t0 = time.time()
    for i, s in enumerate(todo):
        save_np(out / f"{s['md5']}.npy", predict(m, c.song_feats(s), dev))
        if i % 25 == 0: log(f"sft train probs {i}/{len(todo)} ({time.time()-t0:.0f}s)")
    log(f"stage sft done ({time.time()-t0:.0f}s)")


def train_fold(songs, steps, seed):
    torch.manual_seed(seed)
    m = DrumPolicy(adtof_init=True).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, steps)))))
    rng = np.random.default_rng(seed)
    t0, run = time.time(), 0.0
    for st in range(steps):
        m.train()
        x, y, mk = c.random_crops(rng, 16, 400, songs)
        x = spec_augment(x, rng).to(dev); y, mk = y.to(dev), mk.to(dev)
        loss = masked_bce(m(x), y, mk)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step(); run += loss.item()
        if (st + 1) % 100 == 0:
            log(f"  fold seed {seed} step {st+1}/{steps} loss {run/100:.4f} ({time.time()-t0:.0f}s)"); run = 0.0
    return m


def stage_oof():
    out = D / "probs_oof"; out.mkdir(exist_ok=True)
    rng = np.random.default_rng(123)
    idx = rng.permutation(len(c.train))
    halves = [[c.train[i] for i in idx[: len(idx) // 2]], [c.train[i] for i in idx[len(idx) // 2:]]]
    for f in (0, 1):
        tr, te = halves[f], halves[1 - f]
        vdir = D / f"probs_fold{f}_val"; vdir.mkdir(exist_ok=True)
        if SMOKE: te = te[:2]
        if all((out / f"{s['md5']}.npy").exists() for s in te) and all((vdir / f"{s['md5']}.npy").exists() for s in c.val):
            continue
        ck = D / f"fold{f}.pt"
        if ck.exists() and not SMOKE:
            m = DrumPolicy(adtof_init=False).to(dev); m.load_state_dict(torch.load(ck, map_location="cpu"))
        else:
            log(f"training fold {f} on {len(tr)} songs, {STEPS} steps")
            m = train_fold(tr, STEPS, seed=f)
            if not SMOKE: torch.save(m.state_dict(), ck)
        t0 = time.time()
        for s in te:
            if not (out / f"{s['md5']}.npy").exists():
                save_np(out / f"{s['md5']}.npy", predict(m, c.song_feats(s), dev))
        for s in (c.val[:2] if SMOKE else c.val):
            if not (vdir / f"{s['md5']}.npy").exists():
                save_np(vdir / f"{s['md5']}.npy", predict(m, c.song_feats(s), dev))
        log(f"fold {f} predicted {len(te)} train + val ({time.time()-t0:.0f}s)")
        del m; torch.mps.empty_cache()
    # val oof = mean of the two fold models (both never saw val)
    for s in c.val:
        a, b = D / "probs_fold0_val" / f"{s['md5']}.npy", D / "probs_fold1_val" / f"{s['md5']}.npy"
        if a.exists() and b.exists():
            save_np(out / f"{s['md5']}.npy", (np.load(a).astype(np.float32) + np.load(b).astype(np.float32)) / 2)
    with open(D / "oof_halves.txt", "w") as fh:
        for f in (0, 1):
            fh.write(f"fold{f}_train: " + " ".join(s["md5"] for s in halves[f]) + "\n")


with gpu_slot(log):
    log(f"gpu_job start smoke={SMOKE} steps={STEPS}")
    stage_sft()
    stage_oof()
    log("gpu_job done")
