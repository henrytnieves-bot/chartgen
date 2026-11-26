"""Evaluate a checkpoint (or the heuristic baseline) on the held-out val songs."""

from __future__ import annotations

import json

import numpy as np
import torch

from . import audio, config
from .dataset import load_example, offset_bias, ok_records, split_records
from .events import Events, class_counts, decode, lane_counts, micro_f1, playability_violations, prf
from .labels import CLASS_NAMES, N_CLASSES


def evaluate(ckpt: str | None, log=print) -> dict:
    recs = ok_records()
    tr, va = split_records(recs)
    bias = offset_bias(tr)
    model = th = None
    if ckpt:
        from .model import load

        model, ck = load(ckpt, audio.best_device())
        th, bias = ck["thresholds"], ck.get("bias", bias)
    cc = np.zeros((N_CLASSES, 3), dtype=np.int64)
    lc = np.zeros((5, 3), dtype=np.int64)
    viol: dict[str, int] = {}
    n_ev = 0
    for r in va:
        d = load_example(r, bias)
        ref = Events(d["expert_times"], d["expert_pads"].astype(np.int8))
        if model is not None:
            probs = model.predict(torch.from_numpy(d["feats"].astype(np.float32))).numpy()
            ev = decode(probs, th)
        else:
            from .heuristic import heuristic_events

            drums = audio.load_audio(config.PROCESSED_DIR / "stems" / f"{r['md5']}.opus", mono=True)[0]
            ev = heuristic_events(drums, d["feats"])
        cc += class_counts(ev, ref)
        lc += lane_counts(ev, ref)
        for k, v in playability_violations(ev).items():
            viol[k] = viol.get(k, 0) + v
        n_ev += len(ev)
    res = {
        "model": ckpt or "heuristic-baseline",
        "val_songs": len(va),
        "f1": round(micro_f1(cc), 4),
        "lane_f1 (tom/cym merged)": round(micro_f1(lc), 4),
        "per_class_f1": {n: round(prf(*cc[i])[2], 3) for i, n in enumerate(CLASS_NAMES)},
        "violations_per_100_notes": {k: round(100 * v / max(1, n_ev), 2) for k, v in viol.items()},
    }
    log(json.dumps(res, indent=2))
    return res
