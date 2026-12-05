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
    # dgt_ peak picking per class (BD, SD, TT, HH, CY): pre_avg, post_avg, pre_max, post_max, combine (frames)
    "peak": [[10, 1, 2, 1, 2] for _ in range(5)],
    "dgt_gate": 0.0,                       # env gate: drop peaks whose local env max < gate * median(env) (0 = off)
    "dgt_fuse": [0.0, 0.0, 0.0, 0.0, 0.0],  # act *= 1 + w * min(2, localmax(env) / p90(env)) per class (0 = off)
    "ride_win": 1.0, "ride_min_cy": 4, "ride_max_hh": 1,  # CY -> blue (ride) if >=4 CY and <=1 HH within +-1 s
    "tom_min_hits": 6, "tom_min_range_hz": 15.0,          # else every tom goes to blue
}


def detect(song, P=P) -> dict:
    """ADTOF class -> (times [n], strength [n]). Thresholds, peak picking, timing."""
    hits = {}
    act = song.act
    if P["dgt_gate"] > 0 or any(P["dgt_fuse"]):
        env = song.env.astype(np.float32)
        lm = env.copy()
        for d in (1, 2):
            lm[d:] = np.maximum(lm[d:], env[:-d]); lm[:-d] = np.maximum(lm[:-d], env[d:])
        ref = max(float(np.percentile(env, 90)), 1e-4)
    for k in range(5):
        a = act[:, k]
        if P["dgt_fuse"][k] > 0:
            a = a * (1.0 + P["dgt_fuse"][k] * np.minimum(2.0, lm / ref))
        t, s = kit.peaks(a, P["th"][k], *P["peak"][k], return_strength=True)
        if P["dgt_gate"] > 0 and len(t):
            ok = lm[np.clip(np.round(t * kit.FPS).astype(int), 0, len(lm) - 1)] >= P["dgt_gate"] * float(np.median(env))
            t, s = t[ok], s[ok]
        if P["dgt_fuse"][k] > 0 and len(t):  # report raw activation as strength
            s = act[np.clip(np.round(t * kit.FPS).astype(int), 0, len(act) - 1), k]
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


def post(song, events: list, P=P) -> kit.Events:
    """Hard Clone Hero constraints (one gem per lane per instant, <= 2 hand gems), then anything global."""
    if not events:
        return kit.Events(np.zeros(0), np.zeros(0, np.int8), np.zeros(0, np.float32))
    t, pad, pr = zip(*events)
    return kit.finish(t, pad, song.act, probs=pr, resolve=True)


def predict(song, P=P) -> kit.Events:
    hits = detect(song, P)
    return post(song, kick_snare(song, hits, P) + toms(song, hits, P) + cymbals(song, hits, P), P)
