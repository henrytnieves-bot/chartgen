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
    # --- post-stage steady-pattern hole fill (prf_*) ---
    "prf_classes": [int(Pad.SNARE), int(Pad.Y_CYM), int(Pad.B_CYM)],  # pads allowed to be filled
    "prf_src": {int(Pad.SNARE): SD, int(Pad.Y_CYM): HH, int(Pad.B_CYM): CY},  # ADTOF column giving candidates
    "prf_th_fac": 0.3,    # candidate peak threshold = fac * detect threshold of the source class
    "prf_dmin": 0.08, "prf_dmax": 0.45,  # allowed base spacing d (s)
    "prf_drop": 0,        # 1 = drop weak off-grid notes inside a steady stream (variant 4)
    "prf_drop_fac": 1.5,  # drop only if strength < fac * threshold
    "prf_n_side": 2,      # notes on each side that keep spacing d (>=n_side notes per side)
    "prf_sp_tol": 0.15,   # relative spacing tolerance
    "prf_mid_tol": 0.05,  # candidate must be within this (s) of the gap midpoint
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


def cymbals(song, hits, P=P) -> list:
    """HH -> yellow cymbal. CY -> blue (ride) when CY is dense and the hi-hat is silent, else green (crash)."""
    out = [(t, int(Pad.Y_CYM), s) for t, s in zip(*hits[HH])]
    cy, hh = hits[CY][0], hits[HH][0]
    for t, s in zip(*hits[CY]):
        ride = (np.sum(np.abs(cy - t) <= P["ride_win"]) >= P["ride_min_cy"]
                and np.sum(np.abs(hh - t) <= P["ride_win"]) <= P["ride_max_hh"])
        out.append((t, int(Pad.B_CYM if ride else Pad.G_CYM), s))
    return out


def fill_holes(song, events, P=P) -> list:
    """Add a same-class low-threshold candidate at the midpoint of a doubled gap inside a steady stream."""
    if P["prf_n_side"] <= 0 or not P["prf_classes"]:
        return events
    n = int(P["prf_n_side"])
    out = list(events)
    if P["prf_drop"]:
        out = drop_weak(out, P)
    for c in P["prf_classes"]:
        bt = np.sort(np.array([e[0] for e in events if e[1] == c]))
        if len(bt) < 2 * n:
            continue
        k = P["prf_src"][c]
        ct, cs = kit.peaks(song.act[:, k], P["th"][k] * P["prf_th_fac"], return_strength=True)
        if not len(ct):
            continue
        g = np.diff(bt)
        for i in range(n - 1, len(g) - n + 1):
            # hole gap is g[i] (between bt[i], bt[i+1]); left gaps g[i-n+1..i-1], right gaps g[i+1..i+n-1]
            side = np.concatenate([g[i - n + 1:i], g[i + 1:i + n]])
            if not len(side):
                continue
            d = float(np.median(side))
            if not (P["prf_dmin"] <= d <= P["prf_dmax"]):
                continue
            if np.max(np.abs(side - d)) > P["prf_sp_tol"] * d or abs(g[i] - 2 * d) > P["prf_sp_tol"] * 2 * d:
                continue
            mid = 0.5 * (bt[i] + bt[i + 1])
            j = int(np.argmin(np.abs(ct - mid)))
            if abs(ct[j] - mid) <= P["prf_mid_tol"]:
                out.append((float(ct[j]), c, float(cs[j])))
    return out


def drop_weak(events, P=P) -> list:
    """Drop a weak note that sits off-grid between two on-grid notes of a steady stream (same class)."""
    out = []
    dead = set()
    for c in P["prf_classes"]:
        idx = sorted([i for i, e in enumerate(events) if e[1] == c], key=lambda i: events[i][0])
        t = np.array([events[i][0] for i in idx])
        for a in range(2, len(idx) - 2):
            d = t[a + 2] - t[a - 2]
            d = d / 4.0 if False else None
            g_out = t[a + 1] - t[a - 1]  # span of the two outer neighbours when note a is removed
            l, r = t[a - 1] - t[a - 2], t[a + 2] - t[a + 1]
            if not (P["prf_dmin"] <= l <= P["prf_dmax"]) or abs(l - r) > P["prf_sp_tol"] * l:
                continue
            if abs(g_out - l) <= P["prf_sp_tol"] * l and events[idx[a]][2] < P["prf_drop_fac"] * P["th"][P["prf_src"][c]]:
                dead.add(idx[a])
    return [e for i, e in enumerate(events) if i not in dead]


def post(song, events: list, P=P) -> kit.Events:
    """Hard Clone Hero constraints (one gem per lane per instant, <= 2 hand gems), then anything global."""
    if not events:
        return kit.Events(np.zeros(0), np.zeros(0, np.int8), np.zeros(0, np.float32))
    events = fill_holes(song, events, P)
    t, pad, pr = zip(*events)
    return kit.finish(t, pad, song.act, probs=pr, resolve=True)


def predict(song, P=P) -> kit.Events:
    hits = detect(song, P)
    return post(song, kick_snare(song, hits, P) + toms(song, hits, P) + cymbals(song, hits, P), P)
