"""Stage 1: supervised pretraining (behaviour cloning of human pro-drums charts)."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from . import audio, config
from .dataset import CropDataset, load_example, offset_bias, ok_records, split_records
from .events import Events, class_counts, decode, lane_counts, micro_f1, playability_violations, prf
from .labels import CLASS_NAMES, N_CLASSES
from .model import DrumPolicy, atomic_save, save

POS_WEIGHT = 4.0
THRESH_GRID = np.round(np.arange(0.10, 0.86, 0.05), 2)


def spec_augment(x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
    """Light frequency masking + random gain in log-magnitude space."""
    x = x.clone()
    B, T, Fq = x.shape
    for b in range(B):
        if rng.random() < 0.5:
            w = int(rng.integers(2, 10))
            f0 = int(rng.integers(0, Fq - w))
            x[b, :, f0:f0 + w] = 0
        x[b] *= float(rng.uniform(0.85, 1.15))
    return x


def masked_bce(logits, y, mask):
    pw = torch.full((N_CLASSES,), POS_WEIGHT, device=logits.device)
    l = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw, reduction="none")
    return (l * mask).sum() / mask.sum().clamp(min=1)


def predict_songs(model: DrumPolicy, recs: list[dict], bias: float, device: str) -> list[tuple[np.ndarray, Events, dict]]:
    out = []
    model.to(device)
    for r in recs:
        d = load_example(r, bias)
        probs = model.predict(torch.from_numpy(d["feats"].astype(np.float32))).numpy()
        ref = Events(d["expert_times"], d["expert_pads"].astype(np.int8))
        out.append((probs, ref, d))
    return out


def tune_thresholds(preds) -> np.ndarray:
    """Per-class threshold maximising that class's F1 summed over the val songs."""
    best = np.full(N_CLASSES, 0.5, dtype=np.float32)
    for c in range(N_CLASSES):
        scores = []
        for th in THRESH_GRID:
            tp = ne = nr = 0
            for probs, ref, _ in preds:
                ev = decode(probs, np.where(np.arange(N_CLASSES) == c, th, 2.0), resolve=False)
                k = class_counts(ev, ref)[c]
                tp, ne, nr = tp + k[0], ne + k[1], nr + k[2]
            scores.append(prf(tp, ne, nr)[2])
        best[c] = THRESH_GRID[int(np.argmax(scores))]
    return best


def score(preds, thresholds) -> dict:
    cc = np.zeros((N_CLASSES, 3), dtype=np.int64)
    lc = np.zeros((5, 3), dtype=np.int64)
    viol, n_ev = 0, 0
    for probs, ref, _ in preds:
        ev = decode(probs, thresholds)
        cc += class_counts(ev, ref)
        lc += lane_counts(ev, ref)
        viol += sum(playability_violations(ev).values())
        n_ev += len(ev)
    return {
        "f1": micro_f1(cc),
        "lane_f1": micro_f1(lc),
        "per_class": {n: round(prf(*cc[i])[2], 3) for i, n in enumerate(CLASS_NAMES)},
        "violations_per_100": 100 * viol / max(1, n_ev),
    }


def train(epochs: int = 30, batch: int = 16, lr: float = 3e-4, adtof_init: bool = True,
          out: str = "sft.pt", resume: bool = False, log=print) -> None:
    device = audio.best_device()
    recs = ok_records()
    if len(recs) < 4:
        raise SystemExit(f"only {len(recs)} usable songs; run `chartgen download` and `chartgen build` first")
    tr, va = split_records(recs)
    bias = offset_bias(tr)
    log(f"{len(tr)} train / {len(va)} val songs, offset bias {bias * 1000:+.1f} ms, device {device}")

    model = DrumPolicy(adtof_init=adtof_init).to(device)
    ds = CropDataset(tr, bias, crop=400, crops_per_song=16)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    total = epochs * len(dl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    rng = np.random.default_rng(0)

    state_path = config.CHECKPOINT_DIR / f"{out}.state"
    start = 1
    if resume and state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        rng.bit_generator.state = st["rng"]
        best, start = st["best"], st["epoch"] + 1
        log(f"resumed from epoch {st['epoch']} (best val f1 {best['f1']:.3f})")
    else:
        # Zero-shot score of the ADTOF-initialised head, so training progress is measurable.
        preds = predict_songs(model, va, bias, device)
        th = tune_thresholds(preds)
        best = score(preds, th)
        log(f"epoch 0 (init) val {json.dumps(best)}")
        save(model, out, {"thresholds": th, "bias": bias, "val": best, "stage": "sft"})

    for ep in range(start, epochs + 1):
        model.train()
        t0, run = time.time(), 0.0
        for i, (x, y, m) in enumerate(dl):
            x, y, m = spec_augment(x, rng).to(device), y.to(device), m.to(device)
            loss = masked_bce(model(x), y, m)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += loss.item()
        preds = predict_songs(model, va, bias, device)
        th = tune_thresholds(preds)
        s = score(preds, th)
        log(f"epoch {ep} loss {run / len(dl):.4f} val {json.dumps(s)} ({time.time() - t0:.0f}s)")
        if s["f1"] > best["f1"]:
            best = s
            save(model, out, {"thresholds": th, "bias": bias, "val": s, "stage": "sft", "epoch": ep})
            log(f"  saved {out} (f1 {s['f1']:.3f})")
        atomic_save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                     "rng": rng.bit_generator.state, "best": best, "epoch": ep}, state_path)
