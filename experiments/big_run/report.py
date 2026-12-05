"""Score the old (358-song) and new (big corpus) models on the same 31 frozen val songs, same cache,
same scorer, and write exp_dir/report.md + report.json.

Columns: F1 (thresholds tuned on val, as `chartgen train` reports), honest F1 (2-fold cross-tuned),
one-tom F1 (Y/B/G toms merged into a single class: tom identity not scored), per-class F1.
"""
import json
import os
import sys
import time

sys.path.insert(0, "experiments")
import numpy as np

from common import Corpus, decode_fast, exp_dir, full_report, gpu_slot, logger, val_preds
from chartgen import config
from chartgen.events import Events, class_counts, micro_f1
from chartgen.labels import CLASS_NAMES
from chartgen.model import load

NAME = os.environ.get("GRPO_NAME", "big_run")
D = exp_dir(NAME)
log = logger(NAME)
c = Corpus()
TOMS = [CLASS_NAMES.index(n) for n in ("y_tom", "b_tom", "g_tom")]


def one_tom(ev: Events) -> Events:
    p = ev.pads.copy()
    p[np.isin(p, TOMS)] = TOMS[0]
    return Events(ev.times, p)


def one_tom_f1(preds, th) -> float:
    cc = sum(class_counts(one_tom(decode_fast(p, th)), one_tom(r)) for p, r in preds)
    return micro_f1(cc)


MODELS = [
    ("SFT, 358 songs (Nov 26)", "sft.pt"),
    ("GRPO v1 on that SFT (Nov 30)", str(config.DATA_ROOT / "experiments/rl_grpo_fix/v1_best.pt")),
    ("SFT, big corpus (tonight)", "sft_big.pt"),
    ("GRPO v1 on big SFT (tonight)", str(D / "v1_best.pt")),
]
rows = {}
with gpu_slot(log):
    for label, ck in MODELS:
        path = ck if "/" in ck else str(config.CHECKPOINT_DIR / ck)
        if not os.path.exists(path):
            log(f"report: missing {path}")
            continue
        t = time.time()
        m, _ = load(ck, "mps")
        preds = val_preds(m, c, "mps")
        r = full_report(preds)
        r["one_tom_f1"] = one_tom_f1(preds, np.array(r["thresholds"]))
        rows[label] = r
        log(f"report {label}: f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} one-tom {r['one_tom_f1']:.4f} "
            f"({time.time() - t:.0f}s)")

n_train = len(c.train)
lines = [f"# Big local run — {time.strftime('%Y-%m-%d %H:%M')}", "",
         f"Val: the same 31 songs as every earlier run. New models trained on {n_train} songs.", "",
         "| Model | F1 | Honest F1 | One-tom F1 | " + " | ".join(CLASS_NAMES) + " | kick speed /100 |",
         "|---|---|---|---|" + "---|" * len(CLASS_NAMES) + "---|"]
for label, r in rows.items():
    lines.append(f"| {label} | {r['f1']:.4f} | {r['honest_f1']:.4f} | {r['one_tom_f1']:.4f} | "
                 + " | ".join(f"{r['per_class'][n]:.3f}" for n in CLASS_NAMES)
                 + f" | {r['kick_speed_per_100']:.2f} |")
(D / "report.md").write_text("\n".join(lines) + "\n")
(D / "report.json").write_text(json.dumps(rows, indent=1, default=float))
print("\n".join(lines))
