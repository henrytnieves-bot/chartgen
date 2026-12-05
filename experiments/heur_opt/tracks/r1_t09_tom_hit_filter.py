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
    # --- tom hit filter (track r1_t09), prefix thf_
    "thf_lowth": 0.12,       # candidate TT threshold (detect); everything below is never considered
    "thf_th": 0.6,           # TT strength accepted unconditionally (before gates)
    "thf_rec": 0.32,         # recovery floor: weak hits in [rec, th) kept in fill context (== th disables)
    "thf_rec_n": 2, "thf_rec_win": 0.35, "thf_rec_gate": 0.03,
    "thf_tt_min": 0.0,       # absolute strength floor (probe used 0.5)
    "thf_ks_win": 0.03, "thf_ks_ratio": [0.0, 0.0],  # drop TT if a BD/SD peak within win has strength*ratio > TT strength per BD, SD (0 = off; large = drop every TT overlapping BD/SD)
    "thf_snare_pitch": False, "thf_sp_ratio": 0.8, "thf_sp_min": 0.0,
    "thf_cl_n": 0, "thf_cl_win": 0.5, "thf_iso_min": 0.5,  # isolated (<cl_n neighbours in win) hits need strength>=iso_min
    "thf_run_gap": 0.0, "thf_run_ratio": 1.0,  # run thinning (0 = off)
    "tom_min_hits": 6, "tom_min_range_hz": 15.0,          # else every tom goes to blue
}


def detect(song, P=P) -> dict:
    """ADTOF class -> (times [n], strength [n]). Thresholds, peak picking, timing."""
    hits = {}
    for k in range(5):
        t, s = kit.peaks(song.act[:, k], P["th"][k], return_strength=True)
        hits[k] = (t + P["shift"][k], s)
    # low-threshold TT candidates for the tom filter (hits[TT] itself keeps the base threshold)
    t, s = kit.peaks(song.act[:, TT], P["thf_lowth"], return_strength=True)
    hits["TTlow"] = (t + P["shift"][TT], s)
    return hits


def kick_snare(song, hits, P=P) -> list:
    return ([(t, int(Pad.KICK), s) for t, s in zip(*hits[BD])]
            + [(t, int(Pad.SNARE), s) for t, s in zip(*hits[SD])])


def _pitch(a4, t, sr=4000, w=0.15):
    """Dominant frequency (50-500 Hz) in the w seconds after t (same estimator as the 2-means probe)."""
    a = int(t * sr)
    seg = a4[a:a + int(w * sr)]
    if len(seg) < 40:
        return 0.0
    n = 8192
    sp = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n))
    f = np.fft.rfftfreq(n, 1 / sr)
    b = (f >= 50) & (f <= 500)
    return float(f[b][np.argmax(sp[b])])


_MEMO = None  # exploration only: dict song.key -> features (None in production)


def _near(ot, t, win):
    """max index-free helper: for each t, indices of ot within win (sorted arrays) -> (lo, hi) slices."""
    return np.searchsorted(ot, t - win), np.searchsorted(ot, t + win, side="right")


def tom_feats(song, hits, P):
    """Expensive per-song features of the low-threshold TT candidates (cached by the sweep harness)."""
    key = getattr(song, "key", None)
    if _MEMO is not None and key in _MEMO:
        return _MEMO[key]
    t, s = hits["TTlow"]
    a4 = song.audio4k
    pitch = np.array([_pitch(a4, x) for x in t])
    f = {"pitch": pitch}
    if P["thf_snare_pitch"] or _MEMO is not None:
        st, ss = hits[SD]
        bt = hits[BD][0]
        ok = [x for x, y in zip(st, ss) if y >= 0.5 and (len(bt) == 0 or np.min(np.abs(bt - x)) > 0.06)][:60]
        sp = [_pitch(a4, x) for x in ok]
        f["snare_pitch"] = float(np.median(sp)) if len(sp) >= 5 else 0.0
    if _MEMO is not None:
        _MEMO[key] = f
    return f


def tom_select(song, hits, f, P):
    """Which low-threshold TT candidates are toms. Returns boolean mask over hits['TTlow']."""
    t, s = hits["TTlow"]
    n = len(t)
    keep = s >= P["thf_th"]
    if P["thf_rec"] < P["thf_th"]:   # recovery band: weak hits [thf_rec, thf_th) kept if in a fill and clear of BD/SD
        weak = (s >= P["thf_rec"]) & ~keep
        keep |= weak & _fill_ctx(t, s, P["thf_th"], P["thf_rec_n"], P["thf_rec_win"]) & _clear_ks(t, hits, P["thf_rec_gate"])
    # kick/snare overlap gate
    gate = np.zeros(n, bool)
    for k in (BD, SD):
        ot, os_ = hits[k]
        if not len(ot):
            continue
        lo, hi = _near(ot, t, P["thf_ks_win"])
        for i in np.nonzero(hi > lo)[0]:
            if os_[lo[i]:hi[i]].max() * P["thf_ks_ratio"][k] > s[i]:
                gate[i] = True
    if P["thf_snare_pitch"] and f.get("snare_pitch", 0) > 0:
        # a TT hit under a snare hit is only a tom when clearly lower in pitch than the song's snare
        ot, os_ = hits[SD]
        lo, hi = _near(ot, t, P["thf_ks_win"])
        under = (hi > lo)
        gate = gate & ~(under & (f["pitch"] < P["thf_sp_ratio"] * f["snare_pitch"]) & (s >= P["thf_sp_min"]))
    keep &= ~gate
    keep &= s >= P["thf_tt_min"]
    # isolated weak hits dropped unless in a cluster
    if P["thf_cl_n"] > 0 and n:
        cnt = np.zeros(n, int)
        lo, hi = _near(t, t, P["thf_cl_win"])
        cnt = hi - lo - 1
        keep &= (s >= P["thf_iso_min"]) | (cnt >= P["thf_cl_n"])
    if P["thf_run_gap"] > 0 and keep.any():
        # thin very fast tom runs: a hit closer than run_gap to the previous kept hit survives only if it is stronger
        last = -1
        for i in np.nonzero(keep)[0]:
            if last >= 0 and t[i] - t[last] < P["thf_run_gap"] and s[i] <= s[last] * P["thf_run_ratio"]:
                keep[i] = False
            else:
                last = i
    return keep


def _fill_ctx(t, s, th, nmin, win):
    lo, hi = _near(t, t, win)
    # count of other candidate hits with strength >= th inside win
    strong = (s >= th).astype(int)
    cs = np.concatenate([[0], np.cumsum(strong)])
    return (cs[hi] - cs[lo] - strong) >= nmin


def _clear_ks(t, hits, win):
    ok = np.ones(len(t), bool)
    for k in (BD, SD):
        ot = hits[k][0]
        if len(ot):
            lo, hi = _near(ot, t, win)
            ok &= hi <= lo
    return ok


def toms(song, hits, P=P) -> list:
    """TT candidates -> filter (strength / kick-snare bleed / cluster / recovery) -> y/g 2-means on log pitch."""
    t, s = hits["TTlow"]
    if not len(t):
        return []
    f = tom_feats(song, hits, P)
    keep = tom_select(song, hits, f, P)
    t, s, p = t[keep], s[keep], f["pitch"][keep]
    if not len(t):
        return []
    if len(t) >= P["tom_min_hits"] and np.ptp(p) > P["tom_min_range_hz"]:
        x = np.log(np.maximum(p, 1))
        c = np.array([np.quantile(x, .25), np.quantile(x, .75)])
        for _ in range(20):
            a = np.abs(x[:, None] - c[None]).argmin(1)
            if (a == 0).all() or (a == 1).all():
                break
            c = np.array([x[a == 0].mean(), x[a == 1].mean()])
        pad = np.where(x > c.mean(), int(Pad.Y_TOM), int(Pad.G_TOM))
    else:
        pad = np.full(len(t), int(Pad.B_TOM))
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
