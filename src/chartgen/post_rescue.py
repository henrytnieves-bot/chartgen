"""Rescue crashes the model gives no probability to, from the drum-stem spectrogram alone.  OFF by default (not in infer.STAGES).

Stage of the post-processing chain (see post.py):  apply(notes, ctx) -> notes.  It only ADDS green cymbal notes.

A candidate is a spectral onset (rescue_feats.onsets: local maximum of the positive 3-20 kHz flux above the song's 70th percentile) with no
cymbal note of any colour within 100 ms (the same hit seen again; candidates in training were first taken at 40 ms, which counted a charted crash as a miss).  Its score is a six-feature logistic on spectral evidence (rescue_feats.feats_at; "r_" = the feature's
percentile rank among this song's own onsets), fitted on tune_small human charts (positive = isolated human blue/green cymbal within 50 ms,
negative = no human cymbal of any colour within 50 ms; experiments/post/rescue_fit.py).  Candidates scoring >= THR are taken best first, at
least SPACING s from every crash already charted and from every earlier rescue, never onto a tick that already holds a cymbal, a gem in the
green lane, or two hand notes.  Measured outcome (experiments/post/rescue_*.py): the evidence is weak (AUC 0.74 on tune_small, 0.71 on holdout_small, 0.65 on val), precision of the added
notes is ~40% on tune_small (the fit set) and ~15% on holdout_small at ~0.1 notes per song (recall of the missed crashes ~1%): not worth enabling.
"""

from __future__ import annotations

import numpy as np

from . import config
from .labels import PAD_LANE, Pad
from .post import NORMAL, PNote, sort_notes
from .rescue_feats import NAMES, feats_at, floor_of, high_band, hi_flux, onsets, rank_within
from .tempo import quantize

CYM = (int(Pad.Y_CYM), int(Pad.B_CYM), int(Pad.G_CYM))
HANDS = {int(p) for p in Pad if p != Pad.KICK}
THR = 0.24  # score bar (see the curve in experiments/post/rescue_curve.py)
SPACING = 0.5  # s between a rescued crash and any other crash (charted or rescued)
NEAR = 0.10  # a candidate within 100 ms of a charted cymbal is that hit again (decode time vs flux peak differ by up to ~50 ms), not a miss
# (feature, standardisation mean, scale, weight); "r_x" is the within-song percentile rank of feature x
MODEL = (("pre", 0.08315, 0.10228, -0.92463), ("ring", 0.05906, 0.08678, 0.53425), ("hi_abs", 0.28192, 0.15398, 0.50302),
         ("rise", 0.06918, 0.14134, -0.18755), ("ex_mid", -0.00001, 0.18528, -0.23955), ("r_pre", 0.54255, 0.28092, -0.10124))
BIAS = -4.829451


def scores(feats: np.ndarray, frames: np.ndarray) -> np.ndarray:
    """Rule score in 0-1 at the given onset frames of the song (all of its onsets are needed for the per-song ranks)."""
    X = feats_at(feats, frames)
    R = rank_within(X)
    z = np.full(len(frames), BIAS, dtype=np.float64)
    for name, mu, sd, w in MODEL:
        col = (R if name.startswith("r_") else X)[:, NAMES.index(name.removeprefix("r_"))]
        z += w * (col - mu) / sd
    return 1.0 / (1.0 + np.exp(-z))


def apply(notes: list[PNote], ctx, thr: float | None = None, spacing: float | None = None) -> list[PNote]:
    thr = THR if thr is None else thr
    spacing = SPACING if spacing is None else spacing
    F = ctx.feats
    if F is None or len(F) < 400:
        return notes
    fl = hi_flux(F)
    fr = onsets(F, flux=fl)
    if len(fr) == 0:
        return notes
    sc = scores(F, fr)
    t = fr / config.FPS
    cym_t = np.sort(np.array([n.time for n in notes if int(n.pad) in CYM], dtype=np.float64))
    crash_t = [n.time for n in notes if int(n.pad) == int(Pad.G_CYM)]
    if len(cym_t):
        i = np.searchsorted(cym_t, t)
        d = np.minimum(np.abs(t - cym_t[np.clip(i, 0, len(cym_t) - 1)]), np.abs(t - cym_t[np.clip(i - 1, 0, len(cym_t) - 1)]))
        free = d > NEAR + 1e-9
    else:
        free = np.ones(len(t), dtype=bool)
    sel = np.flatnonzero(free & (sc >= thr))
    if len(sel) == 0:
        return notes
    by_tick: dict[int, set] = {}
    for n in notes:
        by_tick.setdefault(n.tick, set()).add(int(n.pad))
    note_t = np.array([n.time for n in notes], dtype=np.float64)
    note_tick = np.array([n.tick for n in notes], dtype=np.int64)
    order = np.argsort(note_t, kind="stable")
    note_t, note_tick = note_t[order], note_tick[order]
    pad = int(Pad.G_CYM)
    lane = PAD_LANE[Pad(pad)]
    added: list[PNote] = []
    taken = list(crash_t)
    for k in sel[np.lexsort((t[sel], -sc[sel]))]:  # best first, ties by time
        time = float(t[k])
        if any(abs(time - c) < spacing for c in taken):
            continue
        j = int(np.searchsorted(note_t, time))
        near = [x for x in (j - 1, j) if 0 <= x < len(note_t) and abs(note_t[x] - time) <= 0.03]
        if near:
            tick = int(note_tick[min(near, key=lambda x: abs(note_t[x] - time))])
        else:
            tick = int(quantize(np.array([time]), np.array([pad]), ctx.grid)[0])
        here = by_tick.get(tick, set())
        if any(q in CYM for q in here) or any(PAD_LANE[Pad(q)] == lane for q in here) or len(here & HANDS) >= 2:
            continue
        by_tick.setdefault(tick, set()).add(pad)
        taken.append(time)
        added.append(PNote(tick, time, Pad(pad), float(sc[k]), NORMAL))
    return sort_notes(notes + added) if added else notes
