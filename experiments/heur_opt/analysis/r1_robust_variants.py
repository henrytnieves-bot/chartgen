"""Ablation variants of best_r1 (generated predict functions). Usage: variant file selects via env VARIANT."""
import os, sys, copy
import numpy as np
HO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HO)
import best_r1 as B
import base as V1
from kit import BD, SD, TT, HH, CY, Pad
import kit

def mk(name):
    P = copy.deepcopy(B.P)
    tom_fn = B.toms
    cym_fn = B.cymbals
    if name == "full":
        pass
    elif name == "no_tom_gate":      # TT back to ADTOF default thr, no strength gate
        P["th"][TT] = 0.32; P["thf_th"] = 0.0
    elif name == "no_tom_2means":    # per-song pitch terciles instead of 2-means (keeps gate)
        def tom_fn(song, hits, P=P):
            t, s = np.asarray(hits[TT][0]), np.asarray(hits[TT][1])
            m = s >= P["thf_th"]; t, s = t[m], s[m]
            if not len(t): return []
            p = np.array([B._pitch(song.audio4k, x, P["tla_win"]) for x in t])
            if len(t) >= P["tom_min_hits"] and np.ptp(p) > P["tom_min_range_hz"]:
                lo, hi = np.quantile(p, [1/3, 2/3])
            else:
                lo = hi = np.median(p)
            pad = np.where(p > hi, int(Pad.Y_TOM), np.where(p < lo, int(Pad.G_TOM), int(Pad.B_TOM)))
            return list(zip(t, pad.tolist(), s))
    elif name == "no_tom_all":
        P["th"][TT] = 0.32; P["thf_th"] = 0.0
        tom_fn = V1.toms
    elif name == "no_kick_thin":
        P["kpp_minrun"] = 10**9
    elif name == "no_bleed":
        P["ccc_cy_dom"] = 0.0
    elif name == "no_snare_rescue":
        P["snr_raw_th"] = 1e9
    elif name == "no_crash_score":
        cym_fn = V1.cymbals
    elif name == "no_holefill":
        P["prf_n_side"] = 10**6
    elif name == "no_th_retune":
        P["th"][BD] = 0.22; P["th"][HH] = 0.22
    else:
        raise ValueError(name)
    def predict(song):
        hits = B.detect(song, P)
        return B.post(song, B.kick_snare(song, hits, P) + tom_fn(song, hits, P) + cym_fn(song, hits, V1.P if name == "no_crash_score" else P), P)
    return predict
