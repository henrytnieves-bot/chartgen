"""Where do added crash notes land on real recordings?  classify by the true label within 50 ms (crash / ride / hi-hat / other drum / nothing)."""
import sys
sys.path.insert(0, "experiments/instr")
import numpy as np
import mdb, enst
TOL = 0.05
def cls_map(which):
    if which == "mdb": return {**mdb.REQ, **mdb.OPT}
    m = {**enst.REQ, **{k: v for k, v in enst.OPT.items()}}
    m.update({"c1": "crash_or_ride", "c4": "crash_or_ride", "c4#ride": None})  # drummer 1's c1 / drummer 3's c4: ride or crash accepted
    return m
def classify_added(added, which):
    """added: [(track, time)] -> counts by nearest true label (within 50 ms), priority crash > crash_or_ride > ride > hihat > other."""
    m = cls_map(which); out = {"n": len(added), "crash": 0, "crash_or_ride_optional": 0, "ride": 0, "hihat": 0, "other_drum": 0, "nothing": 0}
    for tr, t in added:
        lab = np.array([str(x) for x in tr.labels], dtype=object); tt = np.asarray(tr.times, float)
        near = np.abs(tt - t) <= TOL; cl = {m.get(x) for x in lab[near]} - {None}
        if "crash" in cl: out["crash"] += 1
        elif "crash_or_ride" in cl: out["crash_or_ride_optional"] += 1
        elif "ride" in cl: out["ride"] += 1
        elif "hihat" in cl: out["hihat"] += 1
        elif cl: out["other_drum"] += 1
        else: out["nothing"] += 1
    return out
