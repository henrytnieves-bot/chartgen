import sys; sys.path.insert(0, "experiments/post")
import pickle, numpy as np
from snare_lib import OUT
import chartgen.post_snare as ps
from chartgen.events import prf

def load(key, split):
    d = pickle.load(open(OUT / f"table_{key}_{split}.pkl", "rb"))
    R = d["rows"]
    A = {k: np.array([r[k] for r in R]) for k in ("p", "lv", "r", "anchor", "pos", "tp", "dyn", "gt_ghosts")}
    A["md5"] = np.array([r["md5"] for r in R])
    pc = np.array(list(d["pad_counts"].values()))  # [S,8,3]
    A["pc"] = pc.sum(0); A["nsongs"] = len(d["pad_counts"])
    return A

def evaluate(A, dec):
    """dec: 0 keep / 1 ghost / -1 drop per row. Returns dict of snare P/R/F1 strict + lenient, overall F1, ghost & drop per song."""
    pc = A["pc"]; nref = pc[1, 2]
    kept = dec >= 0; gh = dec == 1; tp = A["tp"]
    out = {}
    tps, npd = (tp & kept).sum(), kept.sum()
    out["snare_strict"] = tuple(round(x, 4) for x in prf(tps, npd, nref))
    # lenient: unmatched ghosts are optional (not counted as predictions)
    npl = (kept & ~(gh & ~tp)).sum()
    out["snare_lenient"] = tuple(round(x, 4) for x in prf(tps, npl, nref))
    other = pc.copy(); other[1] = (tps, npd, nref)
    out["overall_f1"] = round(prf(*other.sum(0))[2], 4)
    base = pc.sum(0); out["overall_f1_before"] = round(prf(*base)[2], 4)
    out["snare_before"] = tuple(round(x, 4) for x in prf(*pc[1]))
    n = A["nsongs"]
    out["ghost_per_song"] = round(gh.sum() / n, 2); out["drop_per_song"] = round((~kept).sum() / n, 2)
    out["drop_tp_frac"] = round(float(tp[~kept].mean()) if (~kept).sum() else 0, 3)
    out["ghost_tp_frac"] = round(float(tp[gh].mean()) if gh.sum() else 0, 3)
    out["snare_per_song_before"] = round(len(tp) / n, 1)
    return out

def ftd(A):
    return dict(p=A["p"], r=A["r"], anchor=A["anchor"], pos=A["pos"])
