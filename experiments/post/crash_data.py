"""Cache compact per-song bundles (B probs, human chart notes in corpus time, chart grid) for a split.
usage: crash_data.py <tune_small|holdout_small|val>  -> /Volumes/maxone/chartgen/post/crash/bundle_<split>.pkl"""
import sys, pickle, os
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_data as D, streams_lib as L

OUT = L.POST / "crash"

def make(split, which="B"):
    bs = D.bundles(split, which)
    out = []
    for b in bs:
        out.append({"md5": b["md5"], "probs": b["probs"].astype(np.float16), "knots": b["grid"].knot_times,
                    "htimes": b["ref"].times.astype(np.float64), "hpads": b["ref"].pads.astype(np.int8), "th": b["th"]})
    return out

def load(split):
    return pickle.load(open(OUT / f"bundle_{split}.pkl", "rb"))

if __name__ == "__main__":
    s = sys.argv[1]
    o = make(s)
    pickle.dump(o, open(OUT / f"bundle_{s}.pkl", "wb"))
    print(s, len(o), "songs")
