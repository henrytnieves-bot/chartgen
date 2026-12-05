"""Measure SFT on a train subset (overfitting check) and tune train-side sampling thresholds."""
import json, sys, time
import numpy as np
sys.path.insert(0, "experiments")
from common import Corpus, full_report, val_preds, gpu_slot, exp_dir, logger, load_val_probs

NAME = "rl_grpo_fix"
log = logger(NAME)
c = Corpus()
rng = np.random.default_rng(123)
idx = rng.choice(len(c.train), 40, replace=False)
songs = [c.train[i] for i in idx]
r0 = full_report(load_val_probs("base_sft", c))
log(f"val base_sft {json.dumps(r0)}")
from chartgen.model import load
with gpu_slot(log):
    t = time.time()
    m, ck = load("sft.pt", "mps")
    preds = val_preds(m, c, "mps", songs=songs)
    log(f"predicted 40 train songs in {time.time()-t:.0f}s")
r = full_report(preds)
log(f"train40 sft {json.dumps(r)}")
np.save(exp_dir(NAME) / "train_thresholds.npy", np.array(r["thresholds"], np.float32))
np.savez_compressed(exp_dir(NAME) / "train40_probs.npz", idx=idx, **{f"p{i}": p.astype(np.float16) for i, (p, _) in enumerate(preds)})
