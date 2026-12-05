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
    "fut_on": 1,            # per-song spectral-template confirmation of flux-only kick/snare hits
    "fut_conf": 0.7,        # ADTOF strength of a peak to count as a confident template exemplar
    "fut_flux_th": 0.10,    # peak threshold on the (99th-percentile normalised) per-band spectral flux
    "fut_cos": [0.90, 0.85],  # min cosine to the kick / snare template (and best among the 5 templates)
    "fut_rej": [0.85, 0.0],  # TT / HH: drop hits whose cosine to own-class template (relative to the song median) is below this
    "fut_rej_str": 0.6,     # ...and whose ADTOF strength is below this
    "tom_min_hits": 6, "tom_min_range_hz": 15.0,          # else every tom goes to blue
}


def detect(song, P=P) -> dict:
    """ADTOF class -> (times [n], strength [n]). Thresholds, peak picking, timing."""
    hits = {}
    for k in range(5):
        t, s = kit.peaks(song.act[:, k], P["th"][k], return_strength=True)
        hits[k] = (t + P["shift"][k], s)
    if P.get("fut_on"):
        _fut_add(song, hits, P)
    return hits


def _fut_add(song, hits, P):
    """Per-song unsupervised template test for hits ADTOF missed. Onset spectra (positive log-filterbank
    difference, frame t+1 minus t-3) at confident ADTOF peaks give 5 per-song templates. Spectral-flux peaks
    (3 bands) farther than 50 ms from every detection are classified by cosine to the templates; those that
    are clearly kick or snare (cos >= cut, and the best template) are added to BD / SD."""
    f = song.feats
    T = len(f)
    fp = np.pad(f, ((4, 4), (0, 0)), mode="edge")

    def dv(fr):
        return np.maximum(0.0, fp[fr + 5] - fp[fr + 1])

    tm = np.zeros((5, f.shape[1]), np.float32)
    ok = np.zeros(5, bool)
    for k in range(5):
        t, s = hits[k]
        m = s > P["fut_conf"]
        if m.sum() >= 3:
            fr = np.clip(np.round(t[m] * kit.FPS).astype(int), 0, T - 1)
            tm[k] = dv(fr).mean(0)
            ok[k] = True
    if not (ok[BD] or ok[SD]):
        return
    tn = tm / (np.linalg.norm(tm, axis=1, keepdims=True) + 1e-9)
    for k, cut in ((TT, P["fut_rej"][0]), (HH, P["fut_rej"][1])):
        t, s = hits[k]
        if cut > 0 and ok[k] and len(t):
            fr = np.clip(np.round(t * kit.FPS).astype(int), 0, T - 1)
            v = dv(fr)
            c = (v @ tn[k]) / (np.linalg.norm(v, axis=1) + 1e-9)
            keep = ~((c < cut * np.median(c)) & (s < P["fut_rej_str"]))
            hits[k] = (t[keep], s[keep])
    alldet = np.sort(np.concatenate([hits[k][0] for k in range(5)]))
    fl = np.maximum(0.0, f - np.concatenate([f[:1], f[:-1]]))
    cand = []
    for sl in (slice(0, 30), slice(30, 58), slice(58, f.shape[1])):
        b = fl[:, sl].sum(1)
        b = np.clip(b / (np.percentile(b, 99) + 1e-9), 0, 3)
        cand.append(kit.peaks(b, P["fut_flux_th"]))
    ct = np.unique(np.round(np.concatenate(cand) * kit.FPS).astype(int))
    ct = ct[(ct > 4) & (ct < T - 6)]
    if not len(ct):
        return
    if len(alldet):
        j = np.searchsorted(alldet, ct / kit.FPS)
        d = np.minimum(np.abs(alldet[np.clip(j, 0, len(alldet) - 1)] - ct / kit.FPS),
                       np.abs(alldet[np.clip(j - 1, 0, len(alldet) - 1)] - ct / kit.FPS))
        ct = ct[d > 0.05]
    if not len(ct):
        return
    v = dv(ct)
    cos = (v @ tn.T) / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)
    cos[:, ~ok] = -1
    best = np.argmax(cos, axis=1)
    for k, cut in ((BD, P["fut_cos"][0]), (SD, P["fut_cos"][1])):
        m = (best == k) & (cos[:, k] >= cut)
        if m.any():
            t, s = hits[k]
            hits[k] = (np.concatenate([t, ct[m] / kit.FPS]), np.concatenate([s, song.act[ct[m], k]]))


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
