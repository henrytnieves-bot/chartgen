"""Probe track: alternative toms() stage. Variant via env TOMV: 'v1' | 'two' (2-means y/g, w150 pitch) | 'two_s' (+drop weak TT / TT overlapping kick/snare).
eval: TOMV=two uv run python experiments/heur_opt/kit.py eval experiments/heur_opt/analysis/r1_toms_probe.py --split tune_small"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kit, base
from kit import Pad, BD, SD, TT
P = dict(base.P); P.update(w=0.15, tt_min=0.5, ks_win=0.03, ks_ratio=1.0, mid_d=0.0)
V = os.environ.get("TOMV", "two")

def pitch(a4, t, sr=4000, w=P["w"]):
    a = int(t * sr); seg = a4[a:a + int(w * sr)]
    if len(seg) < 40: return 0.0
    n = 8192; s = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n)); f = np.fft.rfftfreq(n, 1 / sr); b = (f >= 50) & (f <= 500)
    return float(f[b][np.argmax(s[b])])

def toms(song, hits, P=P):
    t, s = hits[TT]
    if not len(t): return []
    keep = np.ones(len(t), bool)
    if V == "two_s":
        keep &= s >= P["tt_min"]
        for k in (BD, SD):
            ot, os_ = hits[k]
            for i, x in enumerate(t):
                j = np.nonzero(np.abs(ot - x) <= P["ks_win"])[0]
                if len(j) and os_[j].max() * P["ks_ratio"] > s[i]: keep[i] = False
    t, s = t[keep], s[keep]
    if not len(t): return []
    p = np.array([pitch(song.audio4k, x) for x in t])
    if V == "v1":
        return base.toms(song, hits, P)
    if len(t) >= 6 and np.ptp(p) > 15:
        x = np.log(np.maximum(p, 1)); c = np.array([np.quantile(x, .25), np.quantile(x, .75)])
        for _ in range(20):
            a = np.abs(x[:, None] - c[None]).argmin(1)
            if (a == 0).all() or (a == 1).all(): break
            c = np.array([x[a == 0].mean(), x[a == 1].mean()])
        mid = c.mean(); d = P["mid_d"] * (c[1] - c[0])
        pad = np.where(np.abs(x - mid) < d, 4, np.where(x > mid, 2, 6))
    else:
        pad = np.full(len(t), 4)
    return list(zip(t, pad.tolist(), s))

def predict(song, P=P):
    hits = base.detect(song, P)
    return base.post(song, base.kick_snare(song, hits, P) + toms(song, hits, P) + base.cymbals(song, hits, P), P)
