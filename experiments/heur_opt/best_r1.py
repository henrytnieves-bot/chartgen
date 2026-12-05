"""Heuristic best round 1 (merged_r1.py with jointly re-tuned parameters).

Joint re-tune (coordinate descent on full tune, 2 passes, ~30 parameters, grids of +-2 steps): the merged
parameters were already at a local optimum. Only th[BD] 0.22 -> 0.20 and th[HH] 0.22 -> 0.20 changed (flat
region, tune F1 0.7578 -> 0.7581). thf_th 0.6 -> 0.67 would add +0.0003 F1 but costs 0.0018 one_tom_f1
(it only helps the exact tom lane), so it was not taken.

Merged round 1 (previous docstring): base.py (v1) + the winning rule changes of the round-1 experiment tracks.

    predict(song) = post(song, kick_snare(...) + toms(...) + cymbals(...))   with hits = detect(song)

Rules and their measured gain on full tune (greedy forward selection, each delta measured on top of the
rules above it; base tune F1 0.7297):
  1. toms   (r1_t08 + r1_t09)  low-threshold TT peaks (th 0.12) kept only if raw strength >= 0.6; lanes by a
            per-song 2-means on log(pitch) (y / g), blue only when < 6 toms or pitch range <= 15 Hz.   +0.0108
  2. kick   (r1_t05)           kick runs (gap < 0.14 s, >= 3 hits) are Expert+ double bass: drop every second
            stroke, keeping the parity that coincides with more snare hits.                              +0.0081
  3. post   (r1_t11)           drop b_cym / g_cym whose CY activation is < 0.7 x max(BD, SD) activation at the
            event frame (cymbal bleed of a kick or snare). The TT half of the track filter was dropped:
            redundant once toms are strength-gated (0.7578 with and without it).                          +0.0023
  4. snare  (r1_t07)           add SD peaks whose raw activation >= 0.22 but whose moving-average-subtracted
            value is below th[SD] (dense rolls / fills).                                                  +0.0032
  5. cymbals (r1_t01)          additive crash score per CY hit (density, isolation, kick coincidence);
            crash (g_cym) if z > 0 else ride (b_cym). Replaces the v1 ride rule.                          +0.0022
  6. post   (r1_t12)           fill a doubled gap inside a steady snare / y_cym / b_cym stream with a
            low-threshold candidate at the gap midpoint.                                                  +0.0012
Tried and not merged (gain on top of the rules above < 0.0005): r1_t04 pulse-gated hat recall (+0.00045),
r1_t13 spectral templates (+0.0001), r1_t03 CY->yellow inside a hat stream (+0.0001), r1_t06 support-phase
kick thinning (-0.0005 vs the snare-phase variant; same mechanism, so only one is kept).
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit  # noqa: E402
from kit import BD, CY, HH, SD, TT, Pad  # noqa: E402

P = {
    "th": [0.20, 0.24, 0.12, 0.20, 0.30],  # peak thresholds: BD, SD, TT, HH, CY (TT low: strength gate is in thf_th)
    "shift": [0.0, 0.0, 0.0, 0.0, 0.0],    # seconds added to each class's onset times
    # --- toms
    "thf_th": 0.6,            # minimum raw TT activation of a tom hit
    "tla_win": 0.15,          # s, window after the hit for the pitch estimate (FFT peak, 50-500 Hz)
    "tom_min_hits": 6,        # fewer toms than this in a song -> every tom is blue
    "tom_min_range_hz": 15.0,  # pitch range at or below this -> every tom is blue
    # --- kick double-bass thinning
    "kpp_thr": 0.14,          # s, consecutive kicks closer than this form a fast run
    "kpp_minrun": 3,          # runs of at least this many kicks are thinned to every second hit
    "kpp_snwin": 0.03,        # s, a kick counts as snare-coincident within this window
    # --- snare recall
    "snr_raw_th": 0.22,       # raw SD activation needed for a rescued peak
    "snr_lo": 0.02,           # minimum moving-average-subtracted value of a rescued peak
    # --- ride vs crash score z (crash if z > 0)
    "cbn_b": 1.0,             # bias toward crash
    "cbn_w_n05": 0.5,         # penalty per extra CY hit within +-0.5 s (capped at 5)
    "cbn_w_n1": 0.2,          # penalty per extra CY hit within +-1 s (capped at 10)
    "cbn_w_gap": 0.75,        # bonus per second of gap to the nearest CY hit (capped at 4 s)
    "cbn_w_kick": 0.5,        # bonus if a kick fires within 40 ms
    # --- post: cymbal bleed filter
    "ccc_cy_dom": 0.7,        # drop b/g cymbal if CY act < this x max(BD, SD act) at the event frame
    # --- post: steady-stream hole fill (snare, y_cym, b_cym)
    "prf_th_fac": 0.3,        # candidate peak threshold = fac x th of the source class
    "prf_dmin": 0.08, "prf_dmax": 0.45,  # s, allowed stream spacing d
    "prf_n_side": 2,          # gaps on each side of the hole that must keep spacing d
    "prf_sp_tol": 0.15,       # relative spacing tolerance
    "prf_mid_tol": 0.05,      # s, candidate must be this close to the gap midpoint
}
PRF_SRC = {int(Pad.SNARE): SD, int(Pad.Y_CYM): HH, int(Pad.B_CYM): CY}  # fillable pad -> ADTOF column


def detect(song, P=P) -> dict:
    """ADTOF class -> (times [n], strength [n]). Thresholds, peak picking, timing."""
    hits = {}
    for k in range(5):
        t, s = kit.peaks(song.act[:, k], P["th"][k], return_strength=True)
        hits[k] = (t + P["shift"][k], s)
    return hits


def thin_kicks(kt, sd_t, P=P):
    """Boolean keep mask: in every fast run drop every second kick, keeping the phase with more snare hits."""
    keep = np.ones(len(kt), bool)
    if len(kt) < 2:
        return keep
    brk = np.flatnonzero(np.diff(kt) >= P["kpp_thr"]) + 1
    for run in np.split(np.arange(len(kt)), brk):
        if len(run) < P["kpp_minrun"]:
            continue
        phase = 0
        if len(sd_t):
            d = np.abs(kt[run][:, None] - sd_t[None, :]).min(1)
            phase = 0 if (d[0::2] < P["kpp_snwin"]).sum() >= (d[1::2] < P["kpp_snwin"]).sum() else 1
        keep[run[1 - phase::2]] = False
    return keep


def kick_snare(song, hits, P=P) -> list:
    """Kicks (double-bass thinned) and snares (strict peaks + rescued peaks with high raw activation)."""
    st, ss = np.asarray(hits[SD][0]), np.asarray(hits[SD][1])
    ct, cs = kit.peaks(song.act[:, SD], P["snr_lo"], return_strength=True)
    ct = ct + P["shift"][SD]
    for t, s in zip(ct, cs):
        if s >= P["snr_raw_th"] and not (len(st) and np.min(np.abs(st - t)) < 0.021):
            st, ss = np.append(st, t), np.append(ss, s)
    kt, ks = np.asarray(hits[BD][0]), np.asarray(hits[BD][1])
    m = thin_kicks(kt, np.asarray(hits[SD][0]), P)
    return ([(t, int(Pad.KICK), s) for t, s in zip(kt[m], ks[m])]
            + [(t, int(Pad.SNARE), s) for t, s in zip(st, ss)])


def _pitch(a4, t, w, lo=50.0, hi=500.0, sr=4000):
    """Dominant frequency in [lo, hi] Hz of audio4k[t : t + w] (Hann, nfft 8192)."""
    seg = a4[int(t * sr):int(t * sr) + int(w * sr)]
    if len(seg) < 40:
        return 0.0
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=8192))
    f = np.fft.rfftfreq(8192, 1 / sr)
    idx = np.nonzero((f >= lo) & (f <= hi))[0]
    return float(f[idx[np.argmax(sp[idx])]])


def _kmeans2(x):
    """1-D 2-means seeded at the quartiles; returns the two sorted centres."""
    c = np.array([np.quantile(x, .25), np.quantile(x, .75)])
    for _ in range(30):
        a = np.abs(x[:, None] - c[None]).argmin(1)
        nc = np.array([x[a == j].mean() if (a == j).any() else c[j] for j in range(2)])
        if np.allclose(nc, c):
            break
        c = nc
    return np.sort(c)


def toms(song, hits, P=P) -> list:
    """Strong TT hits -> y / g tom by per-song 2-means on log(pitch); blue if too few hits or no pitch range."""
    t, s = np.asarray(hits[TT][0]), np.asarray(hits[TT][1])
    m = s >= P["thf_th"]
    t, s = t[m], s[m]
    if not len(t):
        return []
    p = np.array([_pitch(song.audio4k, x, P["tla_win"]) for x in t])
    if len(t) >= P["tom_min_hits"] and np.ptp(p) > P["tom_min_range_hz"]:
        x = np.log(np.maximum(p, 1))
        pad = np.where(x > _kmeans2(x).mean(), int(Pad.Y_TOM), int(Pad.G_TOM))
    else:
        pad = np.full(len(t), int(Pad.B_TOM))
    return list(zip(t, pad.tolist(), s))


def _cnt(a, t, w):
    """Number of entries of sorted array a within +-w of each t."""
    return np.searchsorted(a, t + w, "right") - np.searchsorted(a, t - w, "left")


def cymbals(song, hits, P=P) -> list:
    """HH -> yellow cymbal. CY -> blue (ride) / green (crash) by an additive per-note score of local CY density,
    isolation (gap to nearest CY hit) and kick coincidence."""
    out = [(t, int(Pad.Y_CYM), s) for t, s in zip(*hits[HH])]
    cy, st = hits[CY]
    n = len(cy)
    if n == 0:
        return out
    gp, gn = np.full(n, 9.0), np.full(n, 9.0)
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


def cymbal_bleed_filter(song, events, P=P) -> list:
    """Drop b_cym / g_cym events whose CY activation is weak relative to a kick or snare at the same frame."""
    t, pad, pr = (np.asarray(x) for x in zip(*events))
    fr = np.clip(np.round(t * kit.FPS).astype(int), 0, len(song.act) - 1)
    a = song.act[fr]
    is_cy = np.isin(pad, [int(Pad.B_CYM), int(Pad.G_CYM)])
    keep = ~(is_cy & (a[:, CY] < P["ccc_cy_dom"] * np.maximum(a[:, BD], a[:, SD])))
    return list(zip(t[keep], pad[keep], pr[keep]))


def fill_holes(song, events, P=P) -> list:
    """Add a same-class low-threshold candidate at the midpoint of a doubled gap inside a steady stream."""
    n = P["prf_n_side"]
    out = list(events)
    for c, k in PRF_SRC.items():
        bt = np.sort(np.array([e[0] for e in events if e[1] == c]))
        if len(bt) < 2 * n:
            continue
        ct, cs = kit.peaks(song.act[:, k], P["th"][k] * P["prf_th_fac"], return_strength=True)
        if not len(ct):
            continue
        g = np.diff(bt)
        for i in range(n - 1, len(g) - n + 1):
            side = np.concatenate([g[i - n + 1:i], g[i + 1:i + n]])  # gaps left and right of hole gap g[i]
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


def post(song, events: list, P=P) -> kit.Events:
    """Cymbal bleed filter, steady-stream hole fill, then the hard Clone Hero constraints
    (one gem per lane per instant, <= 2 hand gems)."""
    if not events:
        return kit.Events(np.zeros(0), np.zeros(0, np.int8), np.zeros(0, np.float32))
    events = fill_holes(song, cymbal_bleed_filter(song, events, P), P)
    t, pad, pr = zip(*events)
    return kit.finish(t, pad, song.act, probs=pr, resolve=True)


def predict(song, P=P) -> kit.Events:
    hits = detect(song, P)
    return post(song, kick_snare(song, hits, P) + toms(song, hits, P) + cymbals(song, hits, P), P)
