"""loss_recipe: warm-start fine-tunes of sft.pt with different loss / label / sampling recipes.

Usage: uv run python experiments/loss_recipe/run.py <variant> [--steps N] [--evals K] [--smoke]

Variants (all warm-start from checkpoints/sft.pt, AdamW, warmup + cosine):
  ctrl     original recipe (BCE pos_weight 4, +-1 frame 0.5 widening, kick masked around Expert+ kicks)
  k2x      kick NOT masked at Expert+ (2x) kick positions -> they become kick negatives, matching the metric
           (reference = Expert chart, which excludes 2x kicks)
  k2x_pcw  k2x + per-class pos_weight (4*sqrt(1/8 / freq), clipped [2,12]) + 30% crops centred on rare tom notes
  k2x_long k2x + longer crops (1200 frames, batch 6) for more song context (cymbal lane conventions)
  k2x_focal k2x + focal loss (gamma 2, alpha via pos_weight 4)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "experiments")
from common import (Corpus, exp_dir, full_report, gpu_slot, logger, save_val_probs, val_preds)  # noqa: E402
from chartgen.model import load  # noqa: E402
from chartgen.train_sft import spec_augment  # noqa: E402

NAME = "loss_recipe"
DEV = "mps"

VARIANTS = {
    "ctrl": dict(k2x_neg=False, pcw=False, rare=0.0, crop=400, batch=16, focal=0.0),
    "k2x": dict(k2x_neg=True, pcw=False, rare=0.0, crop=400, batch=16, focal=0.0),
    "k2x_pcw": dict(k2x_neg=True, pcw=True, rare=0.3, crop=400, batch=16, focal=0.0),
    "k2x_long": dict(k2x_neg=True, pcw=False, rare=0.0, crop=1200, batch=6, focal=0.0),
    "k2x_focal": dict(k2x_neg=True, pcw=False, rare=0.0, crop=400, batch=16, focal=2.0),
    "k2x_long_pcw": dict(k2x_neg=True, pcw=True, rare=0.3, crop=1200, batch=6, focal=0.0),
}


def class_pos_weight(corpus):
    cnt = np.zeros(8)
    for s in corpus.train:
        cnt += np.bincount(s["expert_pads"].astype(int), minlength=8)
    f = cnt / cnt.sum()
    return np.clip(4 * np.sqrt((1 / 8) / f), 2, 12).astype(np.float32)


class Sampler:
    def __init__(self, corpus, cfg, seed):
        self.c, self.cfg = corpus, cfg
        self.rng = np.random.default_rng(seed)
        self.rare = []  # (song index, frame) of rare tom notes in train
        for i, s in enumerate(corpus.train):
            k = np.isin(s["expert_pads"], [2, 4, 6])
            for t in s["expert_times"][k]:
                self.rare.append((i, int(round(t * 100))))
        self.rare = np.array(self.rare)

    def batch(self):
        L, n = self.cfg["crop"], self.cfg["batch"]
        xs, ys, ms = [], [], []
        for _ in range(n):
            if self.cfg["rare"] > 0 and self.rng.random() < self.cfg["rare"]:
                si, fr = self.rare[int(self.rng.integers(len(self.rare)))]
                s = self.c.train[si]
                a = int(np.clip(fr - self.rng.integers(L // 8, L - L // 8), 0, max(0, s["len"] - L)))
            else:
                s = self.c.train[int(self.rng.integers(len(self.c.train)))]
                a = int(self.rng.integers(0, max(1, s["len"] - L)))
            x, y, m = self.c.crop(s, a, L)
            if self.cfg["k2x_neg"]:
                valid = min(L, s["len"] - a)
                m[:valid, 0] = 1.0
            xs.append(x); ys.append(y); ms.append(m)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))


def loss_fn(logits, y, m, pw, focal):
    l = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw, reduction="none")
    if focal > 0:
        p = torch.sigmoid(logits)
        pt = y * p + (1 - y) * (1 - p)
        l = l * (1 - pt).clamp(min=0).pow(focal) * 4.0  # rescale so magnitude ~ BCE
    return (l * m).sum() / m.sum().clamp(min=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--evals", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--init", default="sft.pt")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    cfg = VARIANTS[a.variant]
    tag = a.tag or a.variant
    log = logger(NAME)
    out = exp_dir(NAME)
    c = Corpus()
    pw = torch.from_numpy(class_pos_weight(c) if cfg["pcw"] else np.full(8, 4.0, np.float32)).to(DEV)
    log(f"=== {tag} cfg {cfg} steps {a.steps} lr {a.lr} init {a.init} pos_weight {pw.cpu().numpy().round(2).tolist()}")
    smp = Sampler(c, cfg, seed=0)
    aug_rng = np.random.default_rng(1)
    val_songs = c.val[:3] if a.smoke else None
    eval_at = set(int(round(a.steps * (k + 1) / a.evals)) for k in range(a.evals))
    best, hist = None, []
    with gpu_slot(log):
        model, _ = load(a.init, DEV)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
        warm = min(100, a.steps // 10)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
        t0, run = time.time(), 0.0
        for step in range(1, a.steps + 1):
            model.train()
            x, y, m = smp.batch()
            x = spec_augment(x, aug_rng).to(DEV)
            loss = loss_fn(model(x), y.to(DEV), m.to(DEV), pw, cfg["focal"])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
            if step % 100 == 0:
                log(f"{tag} step {step} loss {run / 100:.4f} ({(time.time() - t0) / step:.2f}s/step)")
                run = 0.0
            if step in eval_at:
                te = time.time()
                preds = val_preds(model, c, DEV, songs=val_songs)
                r = full_report(preds)
                r["step"] = step
                hist.append(r)
                log(f"{tag} EVAL step {step} f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} kick_speed "
                    f"{r['kick_speed_per_100']:.2f} per_class {json.dumps(r['per_class'])} ({time.time() - te:.0f}s)")
                if not a.smoke and (best is None or r["honest_f1"] > best["honest_f1"]):
                    best = r
                    save_val_probs(NAME, preds, tag)
                    torch.save({"state_dict": model.state_dict(), "thresholds": r["thresholds"], "variant": tag,
                                "cfg": cfg, "report": r}, out / f"{tag}.pt")
                    log(f"  saved {tag} (honest {r['honest_f1']:.4f})")
    if not a.smoke:
        res_p = out / "variants.json"
        allr = json.loads(res_p.read_text()) if res_p.exists() else {}
        allr[tag] = {"cfg": cfg, "steps": a.steps, "lr": a.lr, "init": a.init, "best": best, "history": hist}
        res_p.write_text(json.dumps(allr, indent=2, default=float))
    log(f"=== {tag} done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
