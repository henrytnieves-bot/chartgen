"""Recover missed cymbal hits (mostly crashes): a cymbal peak below the checkpoint's threshold is charted when nothing else
from the cymbal family is charted on that hit and the combined cymbal probability clears a (lower) bar.

Stage of the post-processing chain (see post.py):  apply(notes, ctx) -> notes.  It only ADDS notes.

Why: checkpoint B's cymbal thresholds were tuned on synthetic drum kits; on human charts, sub-threshold cymbal peaks that have
no hi-hat / ride / crash charted on them are real blue/green cymbals far more often than their probability suggests, and
whole sections of crashes can be lost (Blues Traveler - Hook, 4:00-4:45). See experiments/post/crash_*.py.

A candidate is a local maximum (+-RADIUS frames) of p_any = 1 - (1 - p_b)(1 - p_g) with no charted y/b/g cymbal note within
WIN frames. It is charted when p_any >= lo, or (bare hit: no kick/snare/tom probability >= pdrum within WIN frames) p_g >= lo_bare,
or (optional, off) p_any >= lo_sec in a "bare section" (the +-radius_s seconds hold at most max_tk charted hi-hat/ride notes
but at least min_sub candidates). Colour: green if p_g >= bias * p_b else blue.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import config
from .labels import PAD_LANE, Pad
from .post import NORMAL, PNote, sort_notes
from .tempo import quantize

CYM = (int(Pad.Y_CYM), int(Pad.B_CYM), int(Pad.G_CYM))
HANDS = {int(p) for p in Pad if p != Pad.KICK}
RADIUS = 2  # candidate = local maximum within +-2 frames (as events.candidates)

# Tuned on tune_small (experiments/post/crash_tune*.py): generic bar on p_any 0.65 OR a "bare" green bar (p_g >= 0.35 where no
# kick / snare / tom evidence is within +-win frames). The section-aware rule ("sec") did not beat the plain bar on tune_small and is off.
PARAMS = {
    "score": "any",  # "any": p_any, "g": p_g, "max": max(p_b, p_g)
    "lo": 0.65,
    "bias": 1.0,  # green if p_g >= bias * p_b else blue (flat on tune_small: merged score does not see colour)
    "win": 3,
    "floor": 0.15,  # candidates below this are never considered (and not counted for the section context)
    # "bare" hit: no kick / snare / tom evidence within +-win frames (p < pdrum), i.e. a cymbal sounding alone: charted when p_g >= lo_bare
    "bare": {"on": True, "pdrum": 0.10, "lo_bare": 0.35},
    "sec": {"on": False, "radius_s": 2.0, "max_tk": 0, "min_sub": 5, "lo_sec": 0.40},
}


def _score(pb: np.ndarray, pg: np.ndarray, kind: str) -> np.ndarray:
    if kind == "g":
        return pg
    if kind == "max":
        return np.maximum(pb, pg)
    return 1.0 - (1.0 - pb) * (1.0 - pg)


def candidates(probs: np.ndarray, P: dict | None = None):
    """-> (frames, p_any-style score, p_b, p_g) of local maxima with score >= floor."""
    P = P or PARAMS
    pb = np.asarray(probs[:, int(Pad.B_CYM)], dtype=np.float32)
    pg = np.asarray(probs[:, int(Pad.G_CYM)], dtype=np.float32)
    s = _score(pb, pg, P["score"])
    pk = (s >= maximum_filter1d(s, size=2 * RADIUS + 1, mode="constant")) & (s >= P["floor"])
    f = np.flatnonzero(pk)
    return f, s[f], pb, pg


def apply(notes: list[PNote], ctx, params: dict | None = None) -> list[PNote]:
    P = params or PARAMS
    if ctx.probs is None or len(ctx.probs) == 0:
        return notes
    fps = config.FPS
    f, s, pb, pg = candidates(ctx.probs, P)
    if len(f) == 0:
        return notes
    ctimes = sorted(n.time for n in notes if int(n.pad) in CYM)
    tk_times = np.sort(np.array([n.time for n in notes if int(n.pad) in (int(Pad.Y_CYM), int(Pad.B_CYM))], dtype=np.float64))
    ct = np.array(ctimes, dtype=np.float64)
    win = P["win"] / fps
    t = f / fps
    # candidates that are not already covered by a charted cymbal
    if len(ct):
        i = np.searchsorted(ct, t)
        d = np.minimum(np.abs(t - ct[np.clip(i, 0, len(ct) - 1)]), np.abs(t - ct[np.clip(i - 1, 0, len(ct) - 1)]))
        free = d > win + 1e-9
    else:
        free = np.ones(len(t), dtype=bool)
    sec = P["sec"]
    lo = np.full(len(t), P["lo"])
    if sec["on"]:
        r = sec["radius_s"]
        tf = t[free]
        n_sub = np.searchsorted(tf, t + r) - np.searchsorted(tf, t - r)
        n_tk = np.searchsorted(tk_times, t + r) - np.searchsorted(tk_times, t - r)
        bare = (n_tk <= sec["max_tk"]) & (n_sub >= sec["min_sub"])
        lo = np.where(bare, np.minimum(sec["lo_sec"], P["lo"]), P["lo"])
    ok = s >= lo
    bare_cfg = P.get("bare", {"on": False})
    if bare_cfg["on"]:
        drum = ctx.probs[:, [int(Pad.KICK), int(Pad.SNARE), int(Pad.Y_TOM), int(Pad.B_TOM), int(Pad.G_TOM)]].max(1).astype(np.float32)
        dmax = maximum_filter1d(drum, size=2 * P["win"] + 1, mode="nearest")[f]
        ok = ok | ((dmax < bare_cfg["pdrum"]) & (pg[f] >= bare_cfg["lo_bare"]))
    sel = np.flatnonzero(free & ok)
    if len(sel) == 0:
        return notes
    by_tick: dict[int, set] = {}
    for n in notes:
        by_tick.setdefault(n.tick, set()).add(int(n.pad))
    note_t = np.array([n.time for n in notes], dtype=np.float64)
    note_tick = np.array([n.tick for n in notes], dtype=np.int64)
    order = np.argsort(note_t, kind="stable")
    note_t, note_tick = note_t[order], note_tick[order]
    added: list[PNote] = []
    added_t: list[float] = []
    for k in sel:
        time = float(t[k])
        if added_t and min(abs(time - a) for a in added_t) <= win + 1e-9:
            continue
        pad = int(Pad.G_CYM) if pg[f[k]] >= P["bias"] * pb[f[k]] else int(Pad.B_CYM)
        # tick: that of an existing note on the same hit (within 30 ms), else quantised on the chart's grid
        j = int(np.searchsorted(note_t, time))
        near = [x for x in (j - 1, j) if 0 <= x < len(note_t) and abs(note_t[x] - time) <= 0.03]
        if near:
            x = min(near, key=lambda x: abs(note_t[x] - time))
            tick = int(note_tick[x])
        else:
            tick = int(quantize(np.array([time]), np.array([pad]), ctx.grid)[0])
        here = by_tick.get(tick, set())
        lane = PAD_LANE[Pad(pad)]
        if any(PAD_LANE[Pad(q)] == lane for q in here):  # same lane already holds a gem (cymbal or tom)
            continue
        if any(q in CYM for q in here) and pad == int(Pad.B_CYM) and int(Pad.G_CYM) in here:
            continue
        if len(here & HANDS) >= 2:
            continue
        by_tick.setdefault(tick, set()).add(pad)
        added_t.append(time)
        added.append(PNote(tick, time, Pad(pad), float(ctx.prob_at(time, pad)), NORMAL))
    return sort_notes(notes + added)
