"""Test-time augmentation on CPU: predict val with feature transforms, save each as probs, then average.
usage: tta.py <ckpt_path_or_sft.pt> <tag_prefix> [device]"""
import json, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/swa_ensemble")
import numpy as np, torch
from common import Corpus, full_report, logger, save_val_probs, val_preds, exp_dir, load_val_probs
from chartgen.model import load, DrumPolicy
from ens import avg

ck, prefix = sys.argv[1], sys.argv[2]
dev = sys.argv[3] if len(sys.argv) > 3 else "cpu"
torch.set_num_threads(4)
log = logger("swa_ensemble")
c = Corpus()
if ck.endswith("sft.pt"):
    model = load(ck, dev)[0]
else:
    model = DrumPolicy(adtof_init=False); model.load_state_dict(torch.load(ck, map_location="cpu")); model.to(dev)
T = {"g0.9": lambda x: x * 0.9, "g1.1": lambda x: x * 1.1, "g0.8": lambda x: x * 0.8, "g1.2": lambda x: x * 1.2}
res = {}
for k, f in T.items():
    t = time.time()
    p = exp_dir("swa_ensemble") / f"val_probs_{prefix}tta_{k}.npz"
    if p.exists():
        preds = load_val_probs("swa_ensemble", c, f"{prefix}tta_{k}")
    else:
        preds = val_preds(model, c, dev, feats_fn=lambda s: f(c.song_feats(s)).astype(np.float32))
        save_val_probs("swa_ensemble", preds, f"{prefix}tta_{k}")
    r = full_report(preds)
    res[k] = preds
    log(f"TTA {prefix}{k}: f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} ({time.time()-t:.0f}s)")
