"""Spectral evidence for crash-like events straight from the drum-stem features (84 log bands, 100 fps).
Pure numpy/scipy. Band index guide (ADTOF filterbank): 0-19 below ~300 Hz-1 kHz (kick / body), 20-51 ~0.4-3 kHz (snare / toms),
52-83 above ~3 kHz (cymbals, hi-hat): 52-67 ~3-7 kHz, 68-83 ~7-20 kHz."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, percentile_filter

HI0, HI1 = 52, 84
PAD = 130  # frames of edge padding


def _cs(x):  # cumulative sum with leading zero, for O(1) window means
    return np.concatenate([[0.0], np.cumsum(x, dtype=np.float64)])


def wmean(cs, a, b):
    """mean of x[a:b] for integer arrays a<b (indices into the padded series)."""
    return (cs[b] - cs[a]) / np.maximum(b - a, 1)


def high_band(F):
    return np.asarray(F[:, HI0:HI1], dtype=np.float32).mean(1)


def floor_of(hi, size_s=4.0, q=30):
    """slow local floor of the high band: q-th percentile over size_s seconds (computed on a 1/5 subsample, interpolated)."""
    sub = hi[::5]
    fl = percentile_filter(sub, q, size=max(3, int(size_s * 20)), mode="nearest")
    return np.interp(np.arange(len(hi)), np.arange(len(sub)) * 5, fl).astype(np.float32)


def hi_flux(F):
    h = np.asarray(F[:, HI0:HI1], dtype=np.float32)
    return np.maximum(0, np.diff(h, axis=0, prepend=h[:1])).mean(1)


def onsets(F, pct=70.0, radius=3, flux=None):
    """Spectral onsets: local maxima (+-radius frames) of the positive high-band flux above the song's pct-th percentile."""
    fl = hi_flux(F) if flux is None else flux
    thr = np.percentile(fl, pct)
    pk = (fl >= maximum_filter1d(fl, size=2 * radius + 1, mode="nearest")) & (fl > thr) & (fl > 1e-4)
    return np.flatnonzero(pk)


NAMES = ["rise", "rise_lo", "rise_mid", "bw", "ex_s", "ex_l", "ex_mid", "decay", "ring", "pre", "hi_abs", "ratio_l"]


def feats_at(F, frames, hi=None, base=None):
    """-> [n, len(NAMES)] evidence at the given onset frames.
    rise     high-band level jump at the onset (max over f..f+3 minus mean over f-10..f-2)
    rise_lo  same on the low bands 0-19 (kick), rise_mid on bands 20-51 (snare / tom body)
    bw       fraction of bands 36-83 whose rise exceeds 0.04 (width of the burst)
    ex_s     mean high-band excess over the slow floor 0.15-0.5 s after the onset;  ex_l: 0.5-1.0 s
    ex_mid   mean 20-51 band level 0.15-0.5 s after minus before (wash in the mid range)
    decay    mean level at +0.10..0.20 s minus at +0.50..0.70 s (small = long sustain)
    ring     mean (level - floor) at +0.05..0.15 s; pre = same level just before the onset (a wash already ringing)
    hi_abs   absolute high-band peak; ratio_l = ex_l / max(ex_s, eps)"""
    F = np.asarray(F, dtype=np.float32)
    T = len(F)
    if hi is None:
        hi = high_band(F)
    if base is None:
        base = floor_of(hi)
    ex = hi - base
    P = lambda x: np.pad(x, (PAD, PAD), mode="edge")
    hp, exp_ = P(hi), P(ex)
    lo = P(F[:, :20].mean(1)); mid = P(F[:, 20:52].mean(1))
    chs, cex, clo, cmid = _cs(hp), _cs(exp_), _cs(lo), _cs(mid)
    f = np.asarray(frames, dtype=np.int64) + PAD
    w = lambda c, a, b: wmean(c, f + a, f + b)
    peak = np.max(np.stack([hp[f + k] for k in range(0, 4)]), 0)
    rise = peak - w(chs, -10, -2)
    rise_lo = np.max(np.stack([lo[f + k] for k in range(0, 4)]), 0) - w(clo, -10, -2)
    rise_mid = np.max(np.stack([mid[f + k] for k in range(0, 4)]), 0) - w(cmid, -10, -2)
    # bandwidth of the burst
    B = np.asarray(F[:, 36:84], dtype=np.float32)
    Bp = np.pad(B, ((PAD, PAD), (0, 0)), mode="edge")
    after = np.max(np.stack([Bp[f + k] for k in range(0, 4)]), 0)
    before = np.stack([Bp[f + k] for k in range(-10, -2)]).mean(0)
    bw = ((after - before) > 0.04).mean(1)
    ex_s, ex_l = w(cex, 15, 50), w(cex, 50, 100)
    ex_mid = w(cmid, 15, 50) - w(cmid, -10, -2)
    decay = w(chs, 10, 20) - w(chs, 50, 70)
    ring = w(cex, 5, 15)
    pre = w(cex, -10, -2)
    out = np.stack([rise, rise_lo, rise_mid, bw, ex_s, ex_l, ex_mid, decay, ring, pre, peak, ex_l / np.maximum(ex_s, 0.02)], 1)
    return out.astype(np.float32)


def rank_within(X):
    """per-column percentile rank (0-1) of X over the rows (the track's own distribution of onsets)."""
    n = len(X)
    if n < 2:
        return np.full_like(X, 0.5)
    r = np.argsort(np.argsort(X, axis=0, kind="stable"), axis=0, kind="stable")
    return (r / (n - 1)).astype(np.float32)
