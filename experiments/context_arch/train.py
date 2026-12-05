"""Warm-start fine-tuning of sft.pt with longer crops and/or context modules.

uv run python experiments/context_arch/train.py --tag ctrl400 --crop 400 --batch 16 --steps 2000
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "experiments")
sys.path.insert(0, "experiments/context_arch")
from common import Corpus, exp_dir, full_report, gpu_slot, logger, save_val_probs  # noqa: E402
from arch import ContextPolicy, predict_song  # noqa: E402

from chartgen.model import atomic_save, load  # noqa: E402
from chartgen.train_sft import masked_bce, spec_augment  # noqa: E402

NAME = "context_arch"


def evaluate(model, corpus, device, songs=None, **kw):
    out = []
    for s in songs or corpus.val:
        out.append((predict_song(model, corpus.song_feats(s), device, **kw), corpus.ref(s)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--new-lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--attn", action="store_true")
    ap.add_argument("--attn-layers", type=int, default=2)
    ap.add_argument("--gru", action="store_true")
    ap.add_argument("--film", action="store_true")
    ap.add_argument("--freeze-cnn", action="store_true")
    ap.add_argument("--eval-at", default="")  # comma list of steps; final step always evaluated
    ap.add_argument("--ctx-chunk", type=int, default=6000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    log = logger(NAME)
    out = exp_dir(NAME)
    corpus = Corpus()
    device = "mps"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    eval_at = {int(s) for s in a.eval_at.split(",") if s} | {a.steps}
    val_songs = corpus.val[:3] if a.smoke else corpus.val

    with gpu_slot(log):
        base, ck = load("sft.pt", "cpu")
        model = ContextPolicy(base, attn=a.attn, gru=a.gru, film=a.film, attn_layers=a.attn_layers).to(device)
        new = model.new_params()
        new_ids = {id(p) for p in new}
        old = [p for p in model.parameters() if id(p) not in new_ids]
        if a.freeze_cnn:
            for p in model.cnn_blocks.parameters():
                p.requires_grad_(False)
            old = [p for p in old if p.requires_grad]
        groups = [{"params": old, "lr": a.lr}]
        if new:
            groups.append({"params": new, "lr": a.new_lr})
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
        log(f"[{a.tag}] start {vars(a)} new params {sum(p.numel() for p in new)}")

        best_path = out / "best.json"
        gbest = json.loads(best_path.read_text()) if best_path.exists() else {"honest_f1": 0.8165, "tag": "base_sft"}
        vbest = -1.0
        history = []
        t0, run, n = time.time(), 0.0, 0
        for step in range(1, a.steps + 1):
            model.train()
            if a.freeze_cnn:
                model.cnn_blocks.eval()
            x, y, m = corpus.random_crops(rng, a.batch, a.crop)
            x = spec_augment(x, rng).to(device)
            y, m = y.to(device), m.to(device)
            loss = masked_bce(model(x), y, m)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item(); n += 1
            if step % 50 == 0 or (a.smoke and step % 5 == 0):
                log(f"[{a.tag}] step {step} loss {run / n:.4f} {(time.time() - t0) / step:.2f}s/step")
                run, n = 0.0, 0
            if step in eval_at:
                te = time.time()
                preds = evaluate(model, corpus, device, val_songs, ctx_chunk=a.ctx_chunk)
                r = full_report(preds)
                r.update(step=step, tag=a.tag, eval_s=time.time() - te)
                history.append(r)
                log(f"[{a.tag}] EVAL step {step} f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} "
                    f"kick_speed {r['kick_speed_per_100']:.2f} {json.dumps(r['per_class'])} ({r['eval_s']:.0f}s)")
                if a.smoke:
                    continue
                if r["honest_f1"] > vbest:
                    vbest = r["honest_f1"]
                    save_val_probs(NAME, preds, a.tag)
                    atomic_save({"state_dict": model.state_dict(), "thresholds": r["thresholds"], "args": vars(a),
                                 "val": r}, out / f"model_{a.tag}.pt")
                    log(f"[{a.tag}] saved variant best")
                if r["honest_f1"] > gbest["honest_f1"]:
                    gbest = {"honest_f1": r["honest_f1"], "f1": r["f1"], "tag": a.tag, "step": step}
                    save_val_probs(NAME, preds, "best")
                    atomic_save({"state_dict": model.state_dict(), "thresholds": r["thresholds"], "args": vars(a),
                                 "val": r}, out / "model_best.pt")
                    best_path.write_text(json.dumps(gbest))
                    log(f"[{a.tag}] NEW GLOBAL BEST {gbest}")
                (out / f"history_{a.tag}.json").write_text(json.dumps(history, indent=1))
        log(f"[{a.tag}] done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
