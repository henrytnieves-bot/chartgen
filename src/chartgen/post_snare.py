"""Snare dynamics stage: every decoded snare is KEPT (normal), marked GHOST (kept, written as a Clone Hero ghost note) or DROPPED.

Signals (all derived from the separated drum stem's model features, so the stage is identical in calibration and at inference):
  p      model probability of the snare at the onset
  lv     hit level: rise of the summed log-filterbank (all 84 bands) from just before the onset to its peak (frames f-8..f+4)
  r      lv relative to THIS song's reference snare level: log2(lv / median lv of the song's snares with p >= ref_p)
  anchor number of OTHER decoded snares within +-anchor_s seconds
  pos    metrical position of the tick: on the beat / 8th / 16th / other
Rules (numbers tuned on train-song human charts, experiments/post/snare_tune_*.py; see the Params defaults):
  DROP   phantom: a lone snare (<= anchor_max other snares within +-anchor_s s), p < phantom_p, in a song with >= min_conf confident snares
  GHOST  ghost score G = g0 + g_r*clip(r) + g_p*(-log10(1-p)) + g_pos[pos] >= ghost_min (soft, unsure-ish, off the beat), written as a Clone Hero ghost note
  DROP   ... unless p < ghost_floor_p: a soft snare the model is not sure of has to clear that threshold to exist at all
  else   normal
  (the soft-AND-unsure drop of the first design, drop_r / drop_p, is off: on human charts it lost more real snares than phantoms.)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter1d, minimum_filter1d

from . import config
from .labels import Pad
from .post import GHOST, NORMAL, Ctx, PNote, sort_notes
from .tempo import RES


@dataclass(frozen=True)
class Params:
    ref_p: float = 0.9
    anchor_p: float = 0.0
    anchor_r: float = -9.0
    anchor_max: int = 1  # phantom: at most this many other snares within +-anchor_s
    anchor_s: float = 8.0
    drop_r: float = -9.0
    drop_p: float = 0.0
    phantom_r: float = 99.0  # 99 = any level (the tuned grid preferred dropping every un-anchored snare)
    phantom_p: float = 0.98  # a snare the model is this sure of is never a phantom
    min_conf: int = 8  # phantom rule is off in songs with fewer confident snares than this
    g0: float = -2.118
    g_r: float = -0.63
    g_p: float = -0.791
    g_pos: tuple = (0.0, 1.116, 1.978, 0.461)  # on-beat, 8th, 16th, other
    ghost_floor_p: float = 0.7  # a snare that scores as ghost (soft, off-beat) but has p below this is dropped, not ghosted
    ghost_min: float = 0.0  # logit threshold (0 = p(ghost) 0.5); 99 disables ghosts


PARAMS = Params()


def _lv_curve(feats: np.ndarray) -> np.ndarray:
    s = feats.sum(1)
    return maximum_filter1d(s, 5, origin=-2) - minimum_filter1d(s, 9, origin=4)


def position_class(tick: int) -> int:
    b = tick % RES
    return 0 if b == 0 else 1 if b == RES // 2 else 2 if b % (RES // 4) == 0 else 3


def features(notes: list[PNote], ctx: Ctx, prm: Params = PARAMS) -> dict[str, np.ndarray]:
    """Per snare note (in the order they appear in `notes`): arrays p, lv, r, anchor, pos, idx (index into notes)."""
    idx = np.array([i for i, n in enumerate(notes) if n.pad == Pad.SNARE], dtype=int)
    if len(idx) == 0:
        z = np.zeros(0)
        return dict(idx=idx, p=z, lv=z, r=z, anchor=z, pos=z.astype(int), time=z, nconf=z)
    lvc = _lv_curve(ctx.feats)
    t = np.array([notes[i].time for i in idx])
    p = np.array([notes[i].prob for i in idx])
    f = np.clip(np.round(t * config.FPS).astype(int), 0, len(lvc) - 1)
    lv = lvc[f].astype(np.float64)
    sel = p >= prm.ref_p
    ref = np.median(lv[sel]) if sel.sum() >= 8 else np.median(lv)
    r = np.log2(np.maximum(lv, 1e-3) / max(ref, 1e-3))
    good = np.sort(t[(p >= prm.anchor_p) & (r >= prm.anchor_r)])
    lo = np.searchsorted(good, t - prm.anchor_s, "left")
    hi = np.searchsorted(good, t + prm.anchor_s, "right")
    selfgood = ((p >= prm.anchor_p) & (r >= prm.anchor_r)).astype(int)
    anchor = hi - lo - selfgood
    pos = np.array([position_class(notes[i].tick) for i in idx])
    nconf = np.full(len(idx), int(sel.sum()))
    return dict(idx=idx, p=p, lv=lv, r=r, anchor=anchor, pos=pos, time=t, nconf=nconf)


def decide(ft: dict[str, np.ndarray], prm: Params = PARAMS) -> np.ndarray:
    """-> int array per snare: 0 keep, 1 ghost, -1 drop."""
    p, r, anchor, pos = ft["p"], ft["r"], ft["anchor"], ft["pos"]
    drop = ((r < prm.drop_r) & (p < prm.drop_p)) | ((anchor <= prm.anchor_max) & (r < prm.phantom_r) & (p < prm.phantom_p) & (ft["nconf"] >= prm.min_conf))
    g = prm.g0 + prm.g_r * np.clip(r, -6, 2) + prm.g_p * (-np.log10(np.maximum(1 - p, 1e-3))) + np.asarray(prm.g_pos)[pos]
    is_ghost = g >= prm.ghost_min
    out = np.where(is_ghost, GHOST, NORMAL)
    return np.where(drop | (is_ghost & (p < prm.ghost_floor_p)), -1, out)


def apply(notes: list[PNote], ctx: Ctx) -> list[PNote]:
    ft = features(notes, ctx)
    if len(ft["idx"]) == 0:
        return sort_notes(list(notes))
    d = decide(ft)
    out = list(notes)
    drop = set()
    for i, k in zip(ft["idx"], d):
        if k < 0:
            drop.add(int(i))
        elif k == GHOST:
            out[int(i)] = notes[int(i)].with_(dyn=GHOST)
    return sort_notes([n for i, n in enumerate(out) if i not in drop])
