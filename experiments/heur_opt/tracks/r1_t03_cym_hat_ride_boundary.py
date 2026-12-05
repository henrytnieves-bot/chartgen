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
    "chr_cy2y_hhact": 0.3, "chr_cy2y_minhh": 4,           # non-ride CY hit -> yellow if HH act at the hit >= 0.3 and >= 4 HH hits within +-1 s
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
    """HH -> yellow cymbal. CY -> blue (ride) when CY is dense and the hi-hat is silent, else green (crash);
    a would-be crash that sits inside a hi-hat stream and has strong HH activation is a hat (-> yellow)."""
    out = [(t, int(Pad.Y_CYM), s) for t, s in zip(*hits[HH])]
    cy, hh = hits[CY][0], hits[HH][0]
    fr = np.clip(np.round(cy * kit.FPS).astype(int), 0, len(song.act) - 1)
    hh_act = song.act[fr, HH] if len(cy) else np.zeros(0)
    for i, (t, s) in enumerate(zip(*hits[CY])):
        n_hh = np.sum(np.abs(hh - t) <= P["ride_win"])
        ride = np.sum(np.abs(cy - t) <= P["ride_win"]) >= P["ride_min_cy"] and n_hh <= P["ride_max_hh"]
        if ride:
            pad = Pad.B_CYM
        elif hh_act[i] >= P["chr_cy2y_hhact"] and n_hh >= P["chr_cy2y_minhh"]:
            pad = Pad.Y_CYM
        else:
            pad = Pad.G_CYM
        out.append((t, int(pad), s))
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
