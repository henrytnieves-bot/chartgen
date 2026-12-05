"""Heuristic v1 (= src/chartgen/heuristic.py) as a staged pipeline. Copy this file to
experiments/heur_opt/tracks/<your_id>.py and change the stage(s) you own.

    predict(song) = post(song, kick_snare(...) + toms(...) + cymbals(...))   with hits = detect(song)

Stages exchange plain lists of (time_s, pad, prob); `prob` decides who survives a conflict in post().
Only audio-derived fields of `song` may be read (see kit.py). All tunable numbers live in P.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kit  # noqa: E402
from kit import BD, CY, HH, SD, TT, Pad  # noqa: E402

P = {
    "th": [0.22, 0.24, 0.32, 0.22, 0.30],  # peak thresholds: BD, SD, TT, HH, CY (ADTOF defaults)
    "shift": [0.0, 0.0, 0.0, 0.0, 0.0],    # seconds added to each class's onset times
    "ride_win": 1.0, "ride_min_cy": 4, "ride_max_hh": 1,  # CY -> blue (ride) if >=4 CY and <=1 HH within +-1 s
    # cbn_: additive per-note crash score z (crash if z>0) for CY hits; replaces the ride rule above
    "cbn_b": 1.0,        # bias toward crash
    "cbn_w_n05": 0.5,    # penalty per extra CY hit within +-0.5 s (capped at 5)
    "cbn_w_n1": 0.2,     # penalty per extra CY hit within +-1 s (capped at 10)
    "cbn_w_gap": 0.75,   # bonus per second of gap to nearest CY neighbour (capped at 4 s)
    "cbn_w_kick": 0.5,   # bonus if a kick fires within 40 ms
    "tom_min_hits": 6, "tom_min_range_hz": 15.0,          # else every tom goes to blue
}


def detect(song, P=P) -> dict:
    """ADTOF class -> (times [n], strength [n]). Thresholds, peak picking, timing."""
    hits = {}
    for k in range(5):
        t, s = kit.peaks(song.act[:, k], P["th"][k], return_strength=True)
        hits[k] = (t + P["shift"][k], s)
    return hits


def kick_snare(song, hits, P=P) -> list:
    return ([(t, int(Pad.KICK), s) for t, s in zip(*hits[BD])]
            + [(t, int(Pad.SNARE), s) for t, s in zip(*hits[SD])])


def toms(song, hits, P=P) -> list:
    """TT hits -> yellow / blue / green tom by pitch tercile within the song."""
    t, s = hits[TT]
    if not len(t):
        return []
    pitch = np.array([kit.tom_pitch(song.audio4k, x) for x in t])
    if len(t) >= P["tom_min_hits"] and np.ptp(pitch) > P["tom_min_range_hz"]:
        lo, hi = np.quantile(pitch, [1 / 3, 2 / 3])
    else:
        lo = hi = np.median(pitch)
    pad = np.where(pitch > hi, int(Pad.Y_TOM), np.where(pitch < lo, int(Pad.G_TOM), int(Pad.B_TOM)))
    return list(zip(t, pad.tolist(), s))


def _cnt(a, t, w):
    return np.searchsorted(a, t + w, "right") - np.searchsorted(a, t - w, "left")


def cymbals(song, hits, P=P) -> list:
    """HH -> yellow cymbal. CY -> blue (ride) / green (crash) by an additive per-note score of local CY density,
    isolation (gap to nearest CY hit) and kick coincidence."""
    out = [(t, int(Pad.Y_CYM), s) for t, s in zip(*hits[HH])]
    cy, st = hits[CY]
    n = len(cy)
    if n == 0:
        return out
    gp = np.full(n, 9.0)
    gn = np.full(n, 9.0)
    if n > 1:
        d = np.diff(cy)
        gp[1:], gn[:-1] = d, d
    gap = np.minimum(np.minimum(gp, gn), 4.0)
    kick = (_cnt(hits[BD][0], cy, 0.04) > 0).astype(float)
    z = (P["cbn_b"] - P["cbn_w_n05"] * np.minimum(_cnt(cy, cy, 0.5) - 1, 5)
         - P["cbn_w_n1"] * np.minimum(_cnt(cy, cy, 1.0) - 1, 10)
         + P["cbn_w_gap"] * gap + P["cbn_w_kick"] * kick)
    for t, s, c in zip(cy, st, z > 0):
        out.append((t, int(Pad.G_CYM if c else Pad.B_CYM), s))
    return out


def post(song, events: list, P=P) -> kit.Events:
    """Hard Clone Hero constraints (one gem per lane per instant, <= 2 hand gems), then anything global."""
    if not events:
        return kit.Events(np.zeros(0), np.zeros(0, np.int8), np.zeros(0, np.float32))
    t, pad, pr = zip(*events)
    return kit.finish(t, pad, song.act, probs=pr, resolve=True)


def predict(song, P=P) -> kit.Events:
    hits = detect(song, P)
    return post(song, kick_snare(song, hits, P) + toms(song, hits, P) + cymbals(song, hits, P), P)
