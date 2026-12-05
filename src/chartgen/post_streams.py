"""Regular cymbal patterns: fill a single missing slot inside a steady run of hi-hat (y_cym) / ride (b_cym) notes.

Stage of the post-processing chain (see post.py):  apply(notes, ctx) -> notes.

A *run* is a chain of at least MIN_SIDE notes of one cymbal pad whose consecutive ticks are one subdivision d apart
(d in {1/6, 1/4, 1/3, 1/2, 1} beat). A *hole* is a single missing slot between two such chains (the gap between the two
notes is 2d). The run-finding primitives are written for any tick resolution so the same code measures human charts
(own resolution) and the model output (RES = 192).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config
from .labels import Pad
from .post import NORMAL, PNote, sort_notes
from .tempo import RES

# subdivisions in beats, finest first (a note is claimed by the finest subdivision it forms a run on)
SPACINGS = (1 / 6, 1 / 4, 1 / 3, 1 / 2, 1.0)
CYM_PADS = (Pad.Y_CYM, Pad.B_CYM)
MIN_SIDE = 4  # notes required on each side of a hole (and in a run)
TOL_FRAC = 0.03  # tick tolerance as a fraction of the spacing (>= 1 tick)

# Parameters (tuned on train songs, see experiments/post/streams_*.py).
#   theta[cell][periodic] = model probability needed at an empty slot to fill it (>1 = never fill). cell = occupant class x
#   spacing class: occupant "free" (nothing / kick only) or "snare"; spacing "fine" (<= 16th) or "coarse" (8th and slower).
#   periodic = the same slot one bar earlier / later is also a hole (a regular gap or a systematic miss).
#   Slots shared with a crash or another cymbal, same-lane tom, or already holding two hand notes are never filled.
#   drop_intruder[pad] = probability below which a lone note breaking a steady run between slots is removed (0 = never).
PARAMS = {
    "min_side": MIN_SIDE,
    "theta": {"free_coarse": (0.10, 1.01), "free_fine": (1.01, 1.01), "snare_coarse": (1.01, 1.01), "snare_fine": (1.01, 1.01)},
    "drop_intruder": {int(Pad.Y_CYM): 0.0, int(Pad.B_CYM): 0.80},
}


@dataclass
class Hole:
    tick: float  # slot tick (float: midpoint of the two neighbours)
    d: float  # spacing in ticks
    left: int  # notes in the segment left of the hole
    right: int  # notes in the segment right of the hole
    li: int  # index (into the pad's sorted tick array) of the last left note
    ri: int  # index of the first right note
    period_hole: bool = False  # the same slot one bar earlier or later is also a hole in the same run family


def _segments(t: np.ndarray, idx: np.ndarray, d: float, tol: float):
    """Maximal chains of consecutive (in `idx` order) notes whose gaps are within tol of d. -> list of (a, b) positions in idx."""
    if len(idx) < 2:
        return []
    g = np.diff(t[idx].astype(np.float64))
    good = np.abs(g - d) <= tol
    segs, a = [], None
    for k, ok in enumerate(good):
        if ok and a is None:
            a = k
        if not ok and a is not None:
            segs.append((a, k))  # notes a..k inclusive
            a = None
    if a is not None:
        segs.append((a, len(good)))
    return segs


def find_holes(ticks: np.ndarray, res: int = RES, min_side: int = MIN_SIDE, spacings=SPACINGS):
    """Runs and single-slot holes of one pad. ticks: sorted unique chart ticks.

    Returns (holes, n_run_notes, claimed) where holes is a list of Hole (tick index refers to `ticks`),
    n_run_notes = notes inside runs that are part of an extended run (segments of >= min_side notes), and
    claimed[i] marks notes that belong to such a segment."""
    t = np.asarray(ticks, dtype=np.int64)
    claimed = np.zeros(len(t), dtype=bool)
    holes: list[Hole] = []
    for sp in spacings:
        d = sp * res
        tol = max(1.0, TOL_FRAC * d)
        idx = np.flatnonzero(~claimed)
        segs = _segments(t, idx, d, tol)
        segs = [s for s in segs if s[1] - s[0] + 1 >= min_side]
        by_start = {s[0]: s for s in segs}
        for (a, b) in segs:
            # hole after this segment: next unclaimed note starts a segment >= min_side and gap ~ 2d
            if b + 1 < len(idx) and (b + 1) in by_start:
                gap = float(t[idx[b + 1]] - t[idx[b]])
                if abs(gap - 2 * d) <= 2 * tol:
                    a2, b2 = by_start[b + 1]
                    holes.append(Hole(float(t[idx[b]]) + gap / 2.0, d, b - a + 1, b2 - a2 + 1, int(idx[b]), int(idx[b + 1])))
        for (a, b) in segs:
            claimed[idx[a:b + 1]] = True
    return holes, int(claimed.sum()), claimed


def find_intruders(ticks: np.ndarray, res: int = RES, min_side: int = MIN_SIDE, spacings=(1 / 4, 1 / 3, 1 / 2, 1.0)):
    """Lone notes that sit between two slots of an otherwise steady run: ... a  x  b ... where b - a = d, x lies strictly
    between and both neighbours continue the run at spacing d (>= min_side notes each side). -> list of (index of x, d)."""
    t = np.asarray(ticks, dtype=np.float64)
    out, seen = [], set()
    n = len(t)
    for sp in spacings:
        d = sp * res
        tol = max(1.0, TOL_FRAC * d)
        for i in range(1, n - 1):
            if i in seen:
                continue
            ga, gb = t[i] - t[i - 1], t[i + 1] - t[i]
            if abs(ga + gb - d) > 2 * tol or ga < 0.2 * d or gb < 0.2 * d:
                continue
            L = 1
            j = i - 1
            while j > 0 and abs(t[j] - t[j - 1] - d) <= tol:
                L += 1
                j -= 1
            R = 1
            j = i + 1
            while j < n - 1 and abs(t[j + 1] - t[j] - d) <= tol:
                R += 1
                j += 1
            if L >= min_side and R >= min_side:
                out.append((i, d))
                seen.add(i)
    return out


def mark_periodic(holes: list[Hole], res: int, bar_beats: int = 4, tol_frac: float = 0.06):
    """Flag holes whose slot recurs one bar earlier or later (a regular gap in the pattern, e.g. a ride cutting a beat)."""
    ht = np.array([h.tick for h in holes])
    bar = bar_beats * res
    for h in holes:
        tol = max(1.0, tol_frac * h.d)
        h.period_hole = bool(np.any(np.abs(np.abs(ht - h.tick) - bar) <= tol))
    return holes


# ---------------------------------------------------------------- stage
def _occupant_at(notes_by_tick: dict, tick: float, pad: int, tol: float) -> str:
    here = set()
    for k in range(int(np.floor(tick - tol)), int(np.ceil(tick + tol)) + 1):
        here.update(notes_by_tick.get(k, ()))
    here.discard(pad)
    if int(Pad.G_CYM) in here:
        return "crash"
    if here & {int(Pad.Y_CYM), int(Pad.B_CYM)}:
        return "other_cym"
    if here & {int(Pad.Y_TOM), int(Pad.B_TOM), int(Pad.G_TOM)}:
        return "tom"
    if int(Pad.SNARE) in here:
        return "snare"
    if int(Pad.KICK) in here:
        return "kick"
    return "nothing"


_SAME_LANE_TOM = {int(Pad.Y_CYM): int(Pad.Y_TOM), int(Pad.B_CYM): int(Pad.B_TOM)}
_HANDS = {int(p) for p in Pad if p != Pad.KICK}


def classify(by_tick: dict, tick: int, pad: int, tol: float) -> str | None:
    """Occupant class of a slot for filling: "free", "snare", or None when the slot must not be filled."""
    here = set()
    for k in range(int(np.floor(tick - tol)), int(np.ceil(tick + tol)) + 1):
        here.update(by_tick.get(k, ()))
    if pad in here:
        return None
    if int(Pad.G_CYM) in here or here & ({int(Pad.Y_CYM), int(Pad.B_CYM)} - {pad}) or _SAME_LANE_TOM[pad] in here:
        return None
    if len(here & _HANDS) >= 2:
        return None
    return "snare" if int(Pad.SNARE) in here else "free"


def apply(notes: list[PNote], ctx) -> list[PNote]:
    P = PARAMS
    M = P["min_side"]
    by_tick: dict[int, set] = {}
    for n in notes:
        by_tick.setdefault(n.tick, set()).add(int(n.pad))
    add: list[PNote] = []
    drop: set[tuple[int, int]] = set()
    for pad in CYM_PADS:
        ticks = sorted({n.tick for n in notes if n.pad == pad})
        if len(ticks) < 2 * M:
            continue
        tk = np.array(ticks)
        holes, _, _ = find_holes(tk, RES, M)
        mark_periodic(holes, RES)
        for h in holes:
            tick = int(round(h.tick))
            oc = classify(by_tick, tick, int(pad), max(1.0, TOL_FRAC * h.d))
            if oc is None:
                continue
            cell = f"{oc}_{'fine' if h.d <= RES / 4 + 1 else 'coarse'}"
            time = float(ctx.tick_to_sec(tick))
            p = ctx.prob_at(time, int(pad))
            if p < P["theta"][cell][int(h.period_hole)]:
                continue
            add.append(PNote(tick, time, pad, p, NORMAL))
        thr = P["drop_intruder"][int(pad)]
        if thr > 0:
            pr = {n.tick: n for n in notes if n.pad == pad}
            for i, d in find_intruders(tk, RES, M):
                n = pr[int(tk[i])]
                if n.prob < thr and not (by_tick[n.tick] - {int(pad), int(Pad.KICK)}):
                    drop.add((n.tick, int(pad)))
    kept = [n for n in notes if (n.tick, int(n.pad)) not in drop]
    return sort_notes(kept + add)
