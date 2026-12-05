"""Build per-song bundles (human chart on 192 ticks, chart grid, model probs, baseline notes) for a split and cache them.
Usage: streams_data.py <split> <A|B>   -> /Volumes/maxone/chartgen/post/streams/bundle_<split>_<which>.pkl"""
import sys, pickle
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_lib as L
import kit
from common import Corpus
from chartgen.post import Ctx

def bundles(split, which, c=None, d=None):
    c = c or Corpus(); d = d or {s["md5"]: s for s in c.songs}
    ms = [s["md5"] for s in c.val] if split == "val" else [s.md5 for s in kit.songs(split)]
    th = L.thresholds(which)
    out = []
    for m in ms:
        s = d[m]
        h = L.load_human(m, c.ref(s), s["len"])
        p = L.POST / "probs" / which / f"{m}.npy"
        if h is None or not p.exists():
            continue
        probs = np.load(p).astype(np.float32)
        grid = L.chart_grid(h)
        notes = L.model_notes(probs, th, grid)
        out.append({"md5": m, "h": h, "probs": probs, "grid": grid, "th": th, "notes": notes, "ref": c.ref(s)})
    return out

def ctx_of(b):
    return Ctx(b["probs"], None, None, b["grid"], b["th"])

if __name__ == "__main__":
    split, which = sys.argv[1], sys.argv[2]
    bs = bundles(split, which)
    print(split, which, len(bs), "songs")
