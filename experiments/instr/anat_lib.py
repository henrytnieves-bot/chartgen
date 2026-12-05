"""Shared CPU helpers for the anat_* error anatomy (no GPU). Probabilities come from anat_probs.py."""
import sys, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
from pathlib import Path
import numpy as np
from common import decode_fast, tune_thresholds
from chartgen.events import Events, candidates, resolve_conflicts, match_count
from chartgen import config
import mdb, enst
from ipilot_common import OUT, p_any

A = OUT.parent / "anat"
import os
VARS = os.environ.get("ANAT_VARS", "start,inst_all,inst_only").split(",")
TOL = 0.05
CYM = {3: 0, 5: 1, 7: 2}  # pad -> col index hihat/ride/crash
ECLS = {"chh": "hihat", "ohh": "hihat", "rc2": "ride", "rc3": "ride", "rc4": "ride", "c1": "crash", "cr1": "crash", "cr2": "crash",
        "cr5": "crash", "ch1": "crash", "ch5": "crash", "spl2": "crash"}
MCLS = {"CHH": "hihat", "OHH": "hihat", "RDC": "ride", "RDB": "ride", "CRC": "crash", "CHC": "crash", "SPC": "crash"}


def merge_tom(P):
    P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P


def load_probs(V):
    z = np.load(A / f"probs_{V}.npz")
    return {k: z[k] for k in z.files}


def thr(V):
    return np.array(json.load(open(OUT / f"eval_{V}.json"))["thresholds"], np.float32)


def th_cym_any(V):
    return float(json.load(open(OUT / f"eval_{V}.json"))["th_cym_any"])


def dec(P, th):
    return decode_fast(merge_tom(P), th)


def light_tracks(kind):
    """kind enst|mdb -> list of dict(name, drummer, real, times, labels) (c4#ride duplicates dropped; c4 kept as 'c4')."""
    out = []
    if kind == "enst":
        for p in sorted(enst.PROC.glob("*.npz")):
            z = np.load(p)
            out.append(dict(name=p.stem, drummer=int(p.stem[1]), real="_MIDI-" not in p.stem, times=np.asarray(z["times"], float),
                            labels=np.array([str(x) for x in z["labels"]], object)))
    else:
        for p in sorted(mdb.PROC.glob("*.npz")):
            z = np.load(p)
            out.append(dict(name=p.stem, drummer=0, real=True, times=np.asarray(z["times"], float), labels=np.array([str(x) for x in z["labels"]], object)))
    return out


def cls_of(kind, lab):
    return (ECLS if kind == "enst" else MCLS).get(lab)


def cym_events(ev):
    pe = np.asarray(ev.pads); m = np.isin(pe, [3, 5, 7])
    return np.asarray(ev.times, float)[m], pe[m]


def match_col(ct, cp, t):
    """exactly as mdb.score: nearest cymbal event within TOL -> col 0 hihat/1 ride/2 crash, else 3."""
    if len(ct):
        j = int(np.argmin(np.abs(ct - t)))
        if abs(ct[j] - t) <= TOL: return CYM[int(cp[j])]
    return 3


def hits(kind, trs):
    """list of (track idx, time, raw label, class) for required cymbal hits"""
    out = []
    for i, tr in enumerate(trs):
        for t, l in zip(tr["times"], tr["labels"]):
            c = cls_of(kind, l)
            if c in ("hihat", "ride", "crash"): out.append((i, float(t), l, c))
    return out


def cym_conf_events(kind, trs, evs):
    """evs: {name: Events}. -> 3x4 confusion rows hihat/ride/crash cols hihat/ride/crash/none"""
    M = np.zeros((3, 4), np.int64)
    for tr in trs:
        ct, cp = cym_events(evs[tr["name"]])
        for t, l in zip(tr["times"], tr["labels"]):
            c = cls_of(kind, l)
            if c: M[("hihat", "ride", "crash").index(c), match_col(ct, cp, float(t))] += 1
    return M


def frame_probs(P, t, r=3):
    """max over +-r frames of columns y_cym,b_cym,g_cym (cols 3,5,7) around frame round(t*100)."""
    f = int(round(t * config.FPS)); a, b = max(0, f - r), min(len(P), f + r + 1)
    return P[a:b][:, [3, 5, 7]].max(0)
