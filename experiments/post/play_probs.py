"""Cache model probabilities (float16 [T,8]) for tune_small + holdout_small + val songs, checkpoints A and B.
Shared cache: /Volumes/maxone/chartgen/post/probs/<A|B>/<md5>.npy  (atomic write, reused if present)."""
import os, sys
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt")
from pathlib import Path
import numpy as np, torch
import common
from common import Corpus, gpu_slot
import kit
from chartgen import audio
from chartgen.model import load

CK = {"A": "/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt",
      "B": "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt"}
ROOT = Path("/Volumes/maxone/chartgen/post/probs")

def song_list():
    c = Corpus()
    by = {s["md5"]: s for s in c.songs}
    tune = [s.md5 for s in kit.songs("tune_small")]
    hold = [s.md5 for s in kit.songs("holdout_small")]
    val = [s["md5"] for s in c.val]
    return c, by, tune, hold, val

if __name__ == "__main__":
    c, by, tune, hold, val = song_list()
    order = tune + hold + val
    with gpu_slot():
        dev = audio.best_device()
        for key in (sys.argv[1] if len(sys.argv) > 1 else "AB"):
            model, ck = load(CK[key], dev)
            print(key, "thresholds", np.round(ck["thresholds"], 2), flush=True)
            (ROOT / key).mkdir(parents=True, exist_ok=True)
            for i, m in enumerate(order):
                p = ROOT / key / f"{m}.npy"
                if p.exists():
                    continue
                pr = common.predict(model, c.song_feats(by[m]), dev)
                tmp = p.with_name(f".{m}.{os.getpid()}.tmp.npy")
                np.save(tmp, pr.astype(np.float16)); os.replace(tmp, p)
                if i % 20 == 0:
                    print(key, i, len(order), flush=True)
            del model
    print("done")
