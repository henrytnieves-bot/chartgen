"""Time-budgeted SFT on the whole (grown) corpus: same recipe as `chartgen train`
(ADTOF init, AdamW 3e-4, 200-step warmup + cosine, batch 16 x 400-frame crops, spec-augment,
masked BCE) but reading crops from the memmap cache, with the step count sized to the deadline.

Selection matches `chartgen train`: keep the checkpoint with the best val F1 (thresholds tuned on val);
the honest (cross-tuned) F1 is logged alongside. Writes checkpoints/sft_big.pt (+ .state for --resume)
and exp_dir/train_thresholds.npy (tuned on 40 TRAIN songs) for GRPO.

Usage: CHARTGEN_CACHE=... uv run python experiments/big_run/sft.py --deadline <unix ts> [--resume]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, "experiments")
import numpy as np
import torch

from common import Corpus, exp_dir, full_report, gpu_slot, logger, save_val_probs, val_preds, write_result
from chartgen import config
from chartgen.model import DrumPolicy, atomic_save, save
from chartgen.train_sft import masked_bce, spec_augment

ap = argparse.ArgumentParser()
ap.add_argument("--deadline", type=float, required=True, help="unix time by which training + final eval must end")
ap.add_argument("--resume", action="store_true")
ap.add_argument("--out", default="sft_big.pt")
ap.add_argument("--name", default=os.environ.get("GRPO_NAME", "big_run"))
ap.add_argument("--steps", type=int, default=0, help="fix the step count (smoke tests); 0 = size to deadline")
ap.add_argument("--eval_every", type=int, default=2500)
ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()

log = logger(a.name)
D = exp_dir(a.name)
c = Corpus()
dev = "mps"
state_p = config.CHECKPOINT_DIR / f"{a.out}.state"
log(f"=== sft {vars(a)}: {len(c.train)} train / {len(c.val)} val songs, "
    f"{sum(s['len'] for s in c.train) / 100 / 3600:.1f} h of train audio")

with gpu_slot(log):
    torch.manual_seed(0)
    m = DrumPolicy(adtof_init=True).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=1e-4)
    total = [a.steps or 10**9]  # fixed after timing the first steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total[0])))))
    rng = np.random.default_rng(0)
    step, best, hist = 0, {"f1": -1.0}, []
    if a.resume and state_p.exists():
        st = torch.load(state_p, map_location="cpu", weights_only=False)
        m.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        total[0] = st["total"]; sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        step, best, hist = st["step"], st["best"], st["hist"]
        log(f"resumed at step {step}/{total[0]} (best val f1 {best['f1']:.4f})")

    def evaluate():
        t = time.time()
        preds = val_preds(m, c, dev)
        r = full_report(preds)
        log(f"step {step}/{total[0]} val f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} "
            f"kick_speed {r['kick_speed_per_100']:.2f} per_class {json.dumps(r['per_class'])} ({time.time() - t:.0f}s)")
        return r, preds

    def checkpoint():
        atomic_save({"model": m.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "rng": rng.bit_generator.state, "step": step, "total": total[0], "best": best,
                     "hist": hist}, state_p)

    eval_t = 150.0  # seconds per val eval, refined after the first one
    t0, run, t_mark = time.time(), 0.0, None
    while step < total[0]:
        m.train()
        x, y, mk = c.random_crops(rng, a.batch, 400)
        x = spec_augment(x, rng).to(dev); y, mk = y.to(dev), mk.to(dev)
        loss = masked_bce(m(x), y, mk)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step(); run += loss.item(); step += 1
        if step == 50:
            t_mark = time.time()
        if step == 250 and not a.steps and total[0] == 10**9:
            sps = (time.time() - t_mark) / 200
            left = a.deadline - time.time() - 900  # final eval + threshold tuning + slack
            n_evals = left / (sps * a.eval_every + eval_t)
            total[0] = int(step + max(1000, (left - n_evals * eval_t) / sps))
            log(f"{sps:.3f} s/step -> total {total[0]} steps "
                f"(~{total[0] * a.batch / max(1, len(c.train)):.0f} crops per train song)")
        if step % 250 == 0:
            log(f"step {step} loss {run / 250:.4f} lr {sched.get_last_lr()[0]:.2e} ({time.time() - t0:.0f}s)")
            run = 0.0
        if step % a.eval_every == 0 or step == total[0]:
            te = time.time()
            r, preds = evaluate()
            eval_t = time.time() - te
            hist.append({"step": step, **{k: r[k] for k in ("f1", "honest_f1", "kick_speed_per_100")}})
            if r["f1"] > best["f1"]:
                best = r
                save(m, a.out, {"thresholds": np.array(r["thresholds"], np.float32), "bias": c.bias, "val": r,
                                "stage": "sft_big", "step": step})
                save_val_probs(a.name, preds, "sft_best")
                log(f"  saved {a.out}")
            checkpoint()

    log(f"sft done: best val f1 {best['f1']:.4f} honest {best['honest_f1']:.4f}")
    write_result(a.name, {"sft_best": best, "hist": hist, "train_songs": len(c.train)})

    # thresholds for GRPO's sampler, tuned on 40 TRAIN songs (no val leakage), as rl_grpo_fix/setup.py does
    from chartgen.model import load
    mb, _ = load(a.out, dev)
    pick = np.random.default_rng(123).choice(len(c.train), 40, replace=False)
    rt = full_report(val_preds(mb, c, dev, songs=[c.train[i] for i in pick]))
    np.save(D / "train_thresholds.npy", np.array(rt["thresholds"], np.float32))
    log(f"train40 f1 {rt['f1']:.4f}; saved train_thresholds.npy")
