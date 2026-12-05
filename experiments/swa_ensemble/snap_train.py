"""Warm-start from sft.pt, cyclic cosine LR, collect a snapshot at the end of each cycle.

Also tracks an EMA of the weights (decay per step) and evaluates every snapshot on val.
Outputs (exp_dir("swa_ensemble")):
  snap_{k}.pt         state_dict of snapshot k
  ema_{k}.pt          EMA state_dict at the end of cycle k
  val_probs_snap{k}.npz, val_probs_ema{k}.npz (where evaluated)
Usage: uv run python experiments/swa_ensemble/snap_train.py --cycles 8 --steps 358 --lr-max 1.5e-4
"""
import argparse, copy, json, math, sys, time
sys.path.insert(0, "experiments")
import numpy as np
import torch
from common import (Corpus, exp_dir, full_report, gpu_slot, logger, save_val_probs, val_preds)
from chartgen.model import load, DrumPolicy
from chartgen.train_sft import masked_bce, spec_augment

NAME = "swa_ensemble"
ap = argparse.ArgumentParser()
ap.add_argument("--cycles", type=int, default=8)
ap.add_argument("--steps", type=int, default=358)       # steps per cycle (= one SFT epoch)
ap.add_argument("--lr-max", type=float, default=1.5e-4)
ap.add_argument("--lr-min", type=float, default=5e-6)
ap.add_argument("--ema", type=float, default=0.999)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--init", default="sft")                # sft | adtof
ap.add_argument("--prefix", default="")                 # output tag prefix
ap.add_argument("--schedule", default="cyclic")         # cyclic | cosine (one cosine over all cycles, warmup)
ap.add_argument("--eval-every", type=int, default=1)
ap.add_argument("--val-songs", type=int, default=0)     # smoke test: only first n val songs
ap.add_argument("--no-ema-eval", action="store_true")
a = ap.parse_args()

log = logger(NAME)
out = exp_dir(NAME)
c = Corpus()
dev = "mps"
val = c.val[: a.val_songs] if a.val_songs else c.val
log(f"args {vars(a)}")

with gpu_slot(log):
    if a.init == "sft":
        model, ck = load("sft.pt", dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr_max, weight_decay=1e-4)
        st = torch.load("/Volumes/maxone/chartgen/checkpoints/sft.pt.state", map_location="cpu", weights_only=False)
        opt.load_state_dict(st["opt"])  # warm Adam moments
        del st
    else:
        torch.manual_seed(a.seed)
        model = DrumPolicy(adtof_init=True).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr_max, weight_decay=1e-4)
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    total = a.cycles * a.steps

    def lr_at(s):
        if a.schedule == "cyclic":
            u = (s % a.steps) / a.steps
            return a.lr_min + (a.lr_max - a.lr_min) * 0.5 * (1 + math.cos(math.pi * u))
        return a.lr_max * min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))

    rng = np.random.default_rng(1000 + a.seed)
    step = 0
    for k in range(1, a.cycles + 1):
        model.train()
        t0, run = time.time(), 0.0
        for i in range(a.steps):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            x, y, m = c.random_crops(rng, 16, 400)
            x = spec_augment(x, rng).to(dev)
            loss = masked_bce(model(x), y.to(dev), m.to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run += loss.item()
            with torch.no_grad():
                d = a.ema if step > 50 else 0.9
                for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
                    if pe.dtype.is_floating_point:
                        pe.mul_(d).add_(pm, alpha=1 - d)
                    else:
                        pe.copy_(pm)
        tt = time.time() - t0
        torch.save(model.state_dict(), out / f"{a.prefix}snap_{k}.pt")
        torch.save(ema.state_dict(), out / f"{a.prefix}ema_{k}.pt")
        msg = f"cycle {k} step {step} loss {run / a.steps:.4f} train {tt:.0f}s"
        if k % a.eval_every == 0 or k == a.cycles:
            t1 = time.time()
            preds = val_preds(model, c, dev, songs=val)
            r = full_report(preds)
            if not a.val_songs:
                save_val_probs(NAME, preds, f"{a.prefix}snap{k}")
            msg += f" | snap f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} {json.dumps(r['per_class'])}"
            if not a.no_ema_eval and (k % 2 == 0 or k == a.cycles):
                preds = val_preds(ema, c, dev, songs=val)
                r2 = full_report(preds)
                if not a.val_songs:
                    save_val_probs(NAME, preds, f"{a.prefix}ema{k}")
                msg += f" | ema f1 {r2['f1']:.4f} honest {r2['honest_f1']:.4f}"
            msg += f" (eval {time.time() - t1:.0f}s)"
        log(msg)
log("done")
