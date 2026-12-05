"""Same cache as play_probs.py, but ordered B first and tune_small first (to run alongside it)."""
import os, sys
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big"); os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/post")
import numpy as np
import common
from common import gpu_slot
from play_probs import song_list, CK, ROOT
from chartgen import audio
from chartgen.model import load
if __name__ == "__main__":
    c, by, tune, hold, val = song_list()
    with gpu_slot():
        dev = audio.best_device()
        for key in ("B", "A"):
            model, ck = load(CK[key], dev)
            (ROOT / key).mkdir(parents=True, exist_ok=True)
            for m in tune + val + hold:
                p = ROOT / key / f"{m}.npy"
                if p.exists(): continue
                pr = common.predict(model, c.song_feats(by[m]), dev)
                tmp = p.with_name(f".{m}.snare{os.getpid()}.tmp.npy")
                np.save(tmp, pr.astype(np.float16)); os.replace(tmp, p)
            del model
    print("done")
