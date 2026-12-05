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
    "tla_win": 0.15, "tla_delay": 0.0, "tla_parab": 0,  # pitch window (s), start delay after onset, parabolic interp
    "tla_fill": 0.0, "tla_fillw": 1.0, "tla_fallback": int(Pad.B_TOM),  # train-averaging gap, weight; lane when <6 hits
    "tla_cut": "km", "tla_q": 0.5, "tla_gapband": 0.3, "tla_wpow": 1.0, "tla_prior_w": 0.0, "tla_prior_hz": 150.0,
    "tla_three": 0.0, "tla_mid_share": 0.25,
    "tla_spec": 0, "tla_nb": 32,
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


def _pitch(a4, t, w, delay, parab, lo=50.0, hi=500.0, sr=4000):
    """Dominant frequency in [lo,hi] Hz of audio4k[t+delay : t+delay+w] (Hann, nfft 8192)."""
    a = int((t + delay) * sr)
    seg = a4[a:a + int(w * sr)]
    if len(seg) < 40:
        return 0.0
    n = 8192
    s = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n))
    f = np.fft.rfftfreq(n, 1 / sr)
    idx = np.nonzero((f >= lo) & (f <= hi))[0]
    k = idx[np.argmax(s[idx])]
    if parab and 0 < k < len(s) - 1:
        y0, y1, y2 = np.log(s[k - 1] + 1e-9), np.log(s[k] + 1e-9), np.log(s[k + 1] + 1e-9)
        d = y0 - 2 * y1 + y2
        if d < 0:
            return float(f[k] + 0.5 * (y0 - y2) / d * (f[1] - f[0]))
    return float(f[k])


def _kmeans(x, c, w=None):
    w = np.ones(len(x)) if w is None else w
    for _ in range(30):
        a = np.abs(x[:, None] - c[None]).argmin(1)
        nc = np.array([np.average(x[a == j], weights=w[a == j]) if (a == j).any() else c[j] for j in range(len(c))])
        if np.allclose(nc, c):
            break
        c = nc
    return np.sort(c), np.abs(x[:, None] - c[None]).argmin(1)


def _cut(x, w, P):
    """Split point in log-pitch."""
    m = P["tla_cut"]
    if m == "med":
        return np.median(x)
    if m == "q":
        return np.quantile(x, P["tla_q"])
    if m == "gap":  # largest gap in sorted values, restricted to the central quantile band
        xs = np.sort(x)
        n = len(xs)
        lo, hi = int(n * P["tla_gapband"]), int(np.ceil(n * (1 - P["tla_gapband"])))
        g = np.diff(xs)[lo:max(hi - 1, lo + 1)]
        i = lo + int(np.argmax(g))
        return 0.5 * (xs[i] + xs[i + 1])
    c, _ = _kmeans(x, np.array([np.quantile(x, .25), np.quantile(x, .75)]), w if m == "kmw" else None)
    return c.mean()


def _specvec(a4, t, w, sr=4000, nb=32, lo=50.0, hi=450.0):
    """Log-spaced band spectrum (nb bands, 50-450 Hz) of audio4k[t:t+w], normalised to unit L2 after sqrt."""
    a = int(t * sr)
    seg = a4[a:a + int(w * sr)]
    if len(seg) < 40:
        return np.zeros(nb)
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=8192))
    f = np.fft.rfftfreq(8192, 1 / sr)
    e = np.geomspace(lo, hi, nb + 1)
    v = np.array([sp[(f >= e[i]) & (f < e[i + 1])].sum() for i in range(nb)])
    v = np.sqrt(v)
    return v / (np.linalg.norm(v) + 1e-9)


def _spec_lane(song, t, P):
    V = np.array([_specvec(song.audio4k, x, P["tla_win"], nb=P["tla_nb"]) for x in t])
    cen = np.geomspace(50, 450, P["tla_nb"] + 1)
    cen = np.sqrt(cen[:-1] * cen[1:])
    pc = V @ np.log(cen) / (V.sum(1) + 1e-9)  # log-centroid per hit, used to seed and orient
    c = np.stack([V[pc <= np.quantile(pc, .25)].mean(0), V[pc >= np.quantile(pc, .75)].mean(0)])
    for _ in range(30):
        a = ((V[:, None] - c[None]) ** 2).sum(2).argmin(1)
        if (a == 0).all() or (a == 1).all():
            break
        c = np.stack([V[a == j].mean(0) for j in (0, 1)])
    hi = int(np.argmax([pc[a == j].mean() if (a == j).any() else -9 for j in (0, 1)]))
    return a == hi


def toms(song, hits, P=P) -> list:
    """TT hits -> y / g tom by per-song 2-means on log(pitch) (150 ms window); never blue unless too few hits."""
    t, s = hits[TT]
    if not len(t):
        return []
    p = np.array([_pitch(song.audio4k, x, P["tla_win"], P["tla_delay"], P["tla_parab"]) for x in t])
    if len(t) >= P["tom_min_hits"] and np.ptp(p) > P["tom_min_range_hz"]:
        x = np.log(np.maximum(p, 1))
        if P["tla_fill"] > 0:  # average pitch within hit trains (gap <= tla_fill s)
            grp = np.concatenate([[0], np.cumsum(np.diff(t) > P["tla_fill"])])
            xm = np.array([x[grp == g].mean() for g in range(grp[-1] + 1)])
            x = P["tla_fillw"] * xm[grp] + (1 - P["tla_fillw"]) * x
        if P["tla_spec"]:
            return list(zip(t, np.where(_spec_lane(song, t, P), int(Pad.Y_TOM), int(Pad.G_TOM)).tolist(), s))
        w = s ** P["tla_wpow"] if P["tla_cut"] == "kmw" else None
        mid = _cut(x, w, P)
        mid = mid + P["tla_prior_w"] * (np.log(P["tla_prior_hz"]) - mid)  # pull the cut toward an absolute prior
        pad = np.where(x > mid, int(Pad.Y_TOM), int(Pad.G_TOM))
        if P["tla_three"] > 0:  # keep a blue middle cluster only if it is big and well separated
            c, a = _kmeans(x, np.quantile(x, [1 / 6, .5, 5 / 6]))
            sd = np.sqrt(np.mean((x - c[a]) ** 2))
            if (a == 1).mean() >= P["tla_mid_share"] and min(c[1] - c[0], c[2] - c[1]) >= P["tla_three"] * sd:
                pad = np.where(a == 2, int(Pad.Y_TOM), np.where(a == 0, int(Pad.G_TOM), int(Pad.B_TOM)))
    else:
        pad = np.full(len(t), int(P["tla_fallback"]))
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
