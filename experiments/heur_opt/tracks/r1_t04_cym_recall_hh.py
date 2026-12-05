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
    # --- chh_*: context-gated HH/CY detection (track r1_t04)
    "chh_lo": [0.10, 0.10],        # lenient threshold for [HH, CY] candidates (None/0 = off)
    "chh_on": [1, 0],              # enable pulse-gated lenient candidates for [HH, CY]
    "chh_win": 2.0,                # s, window for local IOI estimate from confirmed hits
    "chh_min_conf": 4,             # min confirmed hits in window
    "chh_tol": 0.03,               # s, tolerance to pulse grid
    "chh_kmax": 1,                 # max multiple of IOI from a confirmed hit
    "chh_ioi_min": 0.08, "chh_ioi_max": 0.8,
    "chh_iso_x": [0.0, 0.0],       # drop isolated weak HH/CY hits: act < x and no same-class hit within gap
    "chh_iso_gap": 0.6,
    "chh_fx_on": [0, 0],           # flux-confirmed lenient candidates for [HH, CY]
    "chh_fx_lo": [0.10, 0.10],
    "chh_fx_band": 56,             # first feats band of the high-band flux
    "chh_fx_q": 0.5,               # candidate flux must be >= q * median flux at confirmed hits
    "chh_fx_pulse": 0,             # also require pulse grid
    "chh_hole_on": [0, 0],         # single-hole fill in regular streams for [HH, CY]
    "chh_hole_tol": 0.2,           # relative tolerance of gap vs 2x neighbour IOI
    "chh_hole_act": 0.05,          # min act (max within +-30 ms of midpoint)
    "chh_hole_ioi_max": 0.6,
    "chh_rel": [0.0, 0.0],         # per-song threshold = clip(rel * pctl98(act), tmin, tmax) for [HH, CY] (0 = off)
    "chh_tmin": [0.14, 0.2], "chh_tmax": [0.34, 0.45],
    "chh_dens": [0.0, 0.0],        # density adaptive: strict count/s above this -> threshold * chh_dscale
    "chh_dscale": 0.8,
    "chh_mk_on": 0,                # masked hat under est. kick/snare on pulse grid
    "chh_mk_act": 0.05,            # min HH act (+-30 ms)
    "chh_mk_q": 0.8,               # high-band flux >= q * median at confirmed HH (0 = no flux check)
    "chh_mk_snare_only": 0,
    "tom_min_hits": 6, "tom_min_range_hz": 15.0,          # else every tom goes to blue
}


def detect(song, P=P) -> dict:
    """ADTOF class -> (times [n], strength [n]). Thresholds, peak picking, timing."""
    hits = {}
    for k in range(5):
        th = P["th"][k]
        if k in (HH, CY) and P["chh_rel"][k - HH if k == HH else 1] > 0:
            j = 0 if k == HH else 1
            q = np.percentile(song.act[:, k], 98)
            th = float(np.clip(P["chh_rel"][j] * q, P["chh_tmin"][j], P["chh_tmax"][j]))
        t, s = kit.peaks(song.act[:, k], th, return_strength=True)
        if k in (HH, CY) and P["chh_dens"][0 if k == HH else 1] > 0:
            j = 0 if k == HH else 1
            if len(t) / max(song.seconds, 1.0) > P["chh_dens"][j]:
                t, s = kit.peaks(song.act[:, k], th * P["chh_dscale"], return_strength=True)
        hits[k] = (t + P["shift"][k], s)
    for j, k in enumerate((HH, CY)):
        if P["chh_on"][j]:
            hits[k] = pulse_fill(song.act[:, k], hits[k], P["th"][k], P["chh_lo"][j], P)
    if P["chh_mk_on"]:
        hits[HH] = masked_hat(song, hits, P)
    for j, k in enumerate((HH, CY)):
        if P["chh_hole_on"][j]:
            hits[k] = hole_fill(song.act[:, k], hits[k], P)
    if any(P["chh_fx_on"]):
        fx = hb_flux(song, P)
        for j, k in enumerate((HH, CY)):
            if P["chh_fx_on"][j]:
                hits[k] = flux_fill(song.act[:, k], hits[k], fx, P["th"][k], P["chh_fx_lo"][j], P)
    for j, k in enumerate((HH, CY)):
        if P["chh_iso_x"][j] > 0:
            hits[k] = iso_drop(hits[k], P["chh_iso_x"][j], P["chh_iso_gap"])
    return hits


def hb_flux(song, P):
    f = np.asarray(song.feats[:, P["chh_fx_band"]:], np.float32)
    d = np.maximum(0.0, np.diff(f, axis=0, prepend=f[:1])).sum(1)
    d = np.maximum.reduce([d, np.r_[d[1:], 0], np.r_[0, d[:-1]]])
    return d


def flux_fill(a, strict, fx, th, lo, P):
    S, Ss = strict
    if len(S) < 3:
        return strict
    t, s = kit.peaks(a, lo, return_strength=True)
    if not len(t):
        return strict
    i = np.searchsorted(S, t)
    near = np.minimum(np.abs(S[np.clip(i, 0, len(S) - 1)] - t), np.abs(S[np.clip(i - 1, 0, len(S) - 1)] - t))
    m = near > 0.03
    t, s = t[m], s[m]
    if not len(t):
        return strict
    ref = np.median(fx[np.clip((S * 100).astype(int), 0, len(fx) - 1)])
    v = fx[np.clip((t * 100).astype(int), 0, len(fx) - 1)]
    keep = v >= P["chh_fx_q"] * ref
    t, s = t[keep], s[keep]
    if not len(t):
        return strict
    T = np.concatenate([S, t]); St = np.concatenate([Ss, s])
    o = np.argsort(T)
    return T[o], St[o]


def hole_fill(a, strict, P):
    S, Ss = strict
    if len(S) < 4:
        return strict
    d = np.diff(S)
    addt, adds = [], []
    for i in range(1, len(d) - 1):
        g = d[i]
        if g > 2 * P["chh_hole_ioi_max"]:
            continue
        ioi = 0.5 * (d[i - 1] + d[i + 1])
        if abs(g - 2 * ioi) > P["chh_hole_tol"] * 2 * ioi or abs(d[i - 1] - d[i + 1]) > P["chh_hole_tol"] * ioi:
            continue
        c = 0.5 * (S[i] + S[i + 1])
        f = int(round(c * 100))
        v = a[max(0, f - 3):f + 4].max()
        if v >= P["chh_hole_act"]:
            addt.append(c); adds.append(v)
    if not addt:
        return strict
    T = np.concatenate([S, addt]); St = np.concatenate([Ss, adds])
    o = np.argsort(T)
    return T[o], St[o]


def masked_hat(song, hits, P):
    S, Ss = hits[HH]
    if len(S) < P["chh_min_conf"]:
        return hits[HH]
    ks = hits[SD][0] if P["chh_mk_snare_only"] else np.concatenate([hits[BD][0], hits[SD][0]])
    if not len(ks):
        return hits[HH]
    fx = hb_flux(song, P) if P["chh_mk_q"] > 0 else None
    ref = np.median(fx[np.clip((S * 100).astype(int), 0, len(fx) - 1)]) if fx is not None else 0
    a = song.act[:, HH]
    addt, adds = [], []
    for c in np.sort(ks):
        j = np.searchsorted(S, c)
        if j < len(S) and abs(S[j] - c) <= 0.03 or j > 0 and abs(S[j - 1] - c) <= 0.03:
            continue
        lo_i, hi_i = np.searchsorted(S, [c - P["chh_win"], c + P["chh_win"]])
        if hi_i - lo_i < P["chh_min_conf"]:
            continue
        d = np.diff(S[lo_i:hi_i]); d = d[(d >= P["chh_ioi_min"]) & (d <= P["chh_ioi_max"])]
        if len(d) < P["chh_min_conf"] - 1:
            continue
        ioi = np.median(d)
        seg = np.abs(S[lo_i:hi_i] - c) / ioi
        k = np.round(seg)
        if not ((k >= 1) & (k <= P["chh_kmax"]) & (np.abs(seg - k) * ioi <= P["chh_tol"])).any():
            continue
        f = int(round(c * 100))
        v = a[max(0, f - 3):f + 4].max()
        if v < P["chh_mk_act"]:
            continue
        if fx is not None and fx[max(0, f - 1):f + 4].max() < P["chh_mk_q"] * ref:
            continue
        addt.append(c); adds.append(v)
    if not addt:
        return hits[HH]
    T = np.concatenate([S, addt]); St = np.concatenate([Ss, adds])
    o = np.argsort(T)
    return T[o], St[o]


def iso_drop(h, x, gap):
    t, s = h
    if len(t) < 2:
        return h
    d = np.diff(t)
    prev = np.concatenate([[9e9], d]); nxt = np.concatenate([d, [9e9]])
    iso = np.minimum(prev, nxt) > gap
    m = ~(iso & (s < x))
    return t[m], s[m]


def pulse_fill(a, strict, th, lo, P):
    """Add sub-threshold peaks (>= lo) that sit on the pulse grid of nearby confirmed hits."""
    S, Ss = strict
    if len(S) < P["chh_min_conf"]:
        return strict
    t, s = kit.peaks(a, lo, return_strength=True)
    if not len(t):
        return strict
    i = np.searchsorted(S, t)
    near = np.minimum(np.abs(S[np.clip(i, 0, len(S) - 1)] - t), np.abs(S[np.clip(i - 1, 0, len(S) - 1)] - t))
    m = near > 0.03
    t, s = t[m], s[m]
    keep = np.zeros(len(t), bool)
    dS = np.diff(S)
    for n, c in enumerate(t):
        lo_i, hi_i = np.searchsorted(S, [c - P["chh_win"], c + P["chh_win"]])
        if hi_i - lo_i < P["chh_min_conf"]:
            continue
        d = np.diff(S[lo_i:hi_i])
        d = d[(d >= P["chh_ioi_min"]) & (d <= P["chh_ioi_max"])]
        if len(d) < P["chh_min_conf"] - 1:
            continue
        ioi = np.median(d)
        seg = np.abs(S[lo_i:hi_i] - c) / ioi
        k = np.round(seg)
        ok = (k >= 1) & (k <= P["chh_kmax"]) & (np.abs(seg - k) * ioi <= P["chh_tol"])
        keep[n] = ok.any()
    t, s = t[keep], s[keep]
    if not len(t):
        return strict
    T = np.concatenate([S, t]); St = np.concatenate([Ss, s])
    o = np.argsort(T)
    return T[o], St[o]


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
