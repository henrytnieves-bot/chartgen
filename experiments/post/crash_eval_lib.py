import sys, copy, time
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L
from crash_data import load
from chartgen import post_crash as PC
from chartgen.events import Events, class_counts, micro_f1, prf, decode
from chartgen.post import Ctx
from chartgen.tempo import Grid

TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
MERGE = {7: 5, 6: 4}

def remap(ev, mp):
    p = np.array([mp.get(int(x), int(x)) for x in ev.pads], np.int8)
    return Events(np.asarray(ev.times, float), p)

def prepare(split, th=TH):
    out = []
    for sg in load(split):
        probs = sg["probs"].astype(np.float32)
        grid = Grid(sg["knots"], [], [])
        base = L.model_notes(probs, th, grid)
        ctx = Ctx(probs=probs, feats=None, drums_mono=None, grid=grid, thresholds=th)
        out.append({"md5": sg["md5"], "ctx": ctx, "base": base, "ref": Events(sg["htimes"], sg["hpads"]), "th": th})
    return out

def counts(songs, notes_per_song):
    """-> (strict [8,3], merged [8,3]) summed over songs."""
    s = np.zeros((8, 3), np.int64); m = np.zeros((8, 3), np.int64)
    for sg, notes in zip(songs, notes_per_song):
        ev = L.notes_to_events(notes)
        s += class_counts(ev, sg["ref"])
        m += class_counts(remap(ev, MERGE), remap(sg["ref"], MERGE))
    return s, m

def summary(s, m):
    """overall micro F1 merged / strict, merged cymbal class (b|g) P R F, crash/ride strict P R."""
    cm = prf(*m[5]); out = {"f1_merged": round(micro_f1(m), 5), "f1_strict": round(micro_f1(s), 5),
        "cym_bg_PRF": tuple(round(x, 4) for x in cm), "n_cym_bg": (int(m[5, 1]), int(m[5, 2])),
        "crash_strict_PRF": tuple(round(x, 3) for x in prf(*s[7])), "ride_strict_PRF": tuple(round(x, 3) for x in prf(*s[5])),
        "hihat_PRF": tuple(round(x, 3) for x in prf(*s[3]))}
    return out

def run_stage(songs, params, stage=PC):
    return [stage.apply(list(sg["base"]), sg["ctx"], params) for sg in songs]

def with_(base, **kw):
    p = copy.deepcopy(base)
    for k, v in kw.items():
        if k.startswith("sec_"): p["sec"][k[4:]] = v
        elif k.startswith("bare_"): p["bare"][k[5:]] = v
        else: p[k] = v
    return p
