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
    "kpp_thr": 0.14, "kpp_minrun": 3, "kpp_parity": "snare2", "kpp_snwin": 0.03, "kpp_tie": "first", "kpp_pair": 0.0, "kpp_wkeep": 99.0,
    "kpp_gate_f": 0.0, "kpp_gate_thr": 0.2, "kpp_thr_lo": 0.12, "kpp_minrun_lo": 4,  # kick run thinning (see thin_kicks)
    "tom_min_hits": 6, "tom_min_range_hz": 15.0,          # else every tom goes to blue
}


def detect(song, P=P) -> dict:
    """ADTOF class -> (times [n], strength [n]). Thresholds, peak picking, timing."""
    hits = {}
    for k in range(5):
        t, s = kit.peaks(song.act[:, k], P["th"][k], return_strength=True)
        hits[k] = (t + P["shift"][k], s)
    return hits


def _runs(t, thr):
    brk = np.flatnonzero(np.diff(t) >= thr) + 1
    return np.r_[0, brk], np.r_[brk, len(t)]


def thin_kicks(t, s, sd_t, P=P):
    """Remove alternate strokes of fast kick runs (Expert charts omit Expert+ double-bass second strokes).
    A run = consecutive kicks with gap < thr; runs of >= minrun are thinned to every second hit.
    Optional song gate: songs with few kicks in fast runs use the (smaller) kpp_thr_lo / (larger) kpp_minrun_lo."""
    n = len(t)
    if n < 2:
        return t, s
    t = np.asarray(t); s = np.asarray(s)
    thr, minrun = P["kpp_thr"], P["kpp_minrun"]
    if P["kpp_gate_f"] > 0:
        st, en = _runs(t, P["kpp_gate_thr"])
        frac = sum(b - a for a, b in zip(st, en) if b - a >= 3) / n
        if frac < P["kpp_gate_f"]:
            thr, minrun = P["kpp_thr_lo"], P["kpp_minrun_lo"]
    starts, ends = _runs(t, thr)
    keep = np.ones(n, bool)
    mode = P["kpp_parity"]
    for a, b in zip(starts, ends):
        L = b - a
        if L == 2 and P["kpp_pair"] > 0 and t[a + 1] - t[a] < P["kpp_pair"]:
            keep[a + 1] = False
            continue
        if L < minrun:
            continue
        idx = np.arange(a, b)
        ph = 0
        if mode == "sum":
            ph = 0 if s[idx[0::2]].sum() >= s[idx[1::2]].sum() else 1
        elif mode == "last":
            ph = (L - 1) % 2
        elif mode in ("snare", "snare2") and len(sd_t):
            d = np.abs(t[idx][:, None] - sd_t[None, :]).min(1)
            c0, c1 = (d[0::2] < P["kpp_snwin"]).sum(), (d[1::2] < P["kpp_snwin"]).sum()
            if c0 == c1 and P["kpp_tie"] == "sum":
                ph = 0 if s[idx[0::2]].sum() >= s[idx[1::2]].sum() else 1
            elif c0 == c1 and P["kpp_tie"] == "last":
                ph = (L - 1) % 2
            else:
                ph = (0 if c0 <= c1 else 1) if mode == "snare" else (0 if c0 >= c1 else 1)
        w = P["kpp_wkeep"]
        for i in idx[1 - ph::2]:
            nb = [s[j] for j in (i - 1, i + 1) if a <= j < b]
            if s[i] <= w * np.mean(nb):
                keep[i] = False
    return t[keep], s[keep]


def kick_snare(song, hits, P=P) -> list:
    kt, ks = thin_kicks(hits[BD][0], hits[BD][1], hits[SD][0], P)
    return ([(t, int(Pad.KICK), s) for t, s in zip(kt, ks)]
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


def post(song, events: list, P=P) -> kit.Events:
    """Hard Clone Hero constraints (one gem per lane per instant, <= 2 hand gems), then anything global."""
    if not events:
        return kit.Events(np.zeros(0), np.zeros(0, np.int8), np.zeros(0, np.float32))
    t, pad, pr = zip(*events)
    return kit.finish(t, pad, song.act, probs=pr, resolve=True)


def predict(song, P=P) -> kit.Events:
    hits = detect(song, P)
    return post(song, kick_snare(song, hits, P) + toms(song, hits, P) + cymbals(song, hits, P), P)
