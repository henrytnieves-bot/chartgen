"""Event decoding, matching metrics and playability rules.

These are shared by evaluation, the RL reward and inference, so the thing we
optimise is exactly the thing we measure.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import config
from .labels import CYMBALS, N_CLASSES, PAD_LANE, Pad

TOL = 0.05  # seconds; standard ADT onset tolerance


@dataclass
class Events:
    times: np.ndarray  # float seconds
    pads: np.ndarray  # int Pad
    probs: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.times)

    def sorted(self) -> "Events":
        o = np.lexsort((self.pads, self.times))
        return Events(self.times[o], self.pads[o], None if self.probs is None else self.probs[o])


def candidates(probs: np.ndarray, floor: float = 0.03, radius: int = 2) -> np.ndarray:
    """Boolean [T, C] mask of local maxima above `floor` — the RL action sites."""
    mx = maximum_filter1d(probs, size=2 * radius + 1, axis=0, mode="constant")
    return (probs >= mx) & (probs > floor)


def decode(probs: np.ndarray, thresholds: np.ndarray | float = 0.5, resolve: bool = True) -> Events:
    """Deterministic decoding: local maxima above a per-class threshold."""
    th = np.broadcast_to(np.asarray(thresholds, dtype=np.float32), (N_CLASSES,))
    sel = candidates(probs) & (probs >= th[None, :])
    t, c = np.nonzero(sel)
    ev = Events(t / config.FPS, c.astype(np.int8), probs[t, c]).sorted()
    return resolve_conflicts(ev) if resolve else ev


def resolve_conflicts(ev: Events, window: float = 0.025) -> Events:
    """Enforce hard Clone Hero constraints: one gem per lane per instant (no tom and
    cymbal on the same lane), at most two hand gems at once."""
    if len(ev) == 0 or ev.probs is None:
        return ev
    keep = np.ones(len(ev), dtype=bool)
    for idx in _clusters(ev.times, window):
        lanes: dict[int, int] = {}
        for i in sorted(idx, key=lambda i: -ev.probs[i]):
            lane = PAD_LANE[Pad(ev.pads[i])]
            if lane in lanes:
                keep[i] = False
            else:
                lanes[lane] = i
        hands = [i for i in idx if keep[i] and ev.pads[i] != Pad.KICK]
        for i in sorted(hands, key=lambda i: -ev.probs[i])[2:]:
            keep[i] = False
    return Events(ev.times[keep], ev.pads[keep], ev.probs[keep])


def _clusters(times: np.ndarray, window: float) -> list[list[int]]:
    out, cur = [], []
    for i, t in enumerate(times):
        if cur and t - times[cur[0]] > window:
            out.append(cur)
            cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


# ---------------------------------------------------------------- matching
def match_count(est: np.ndarray, ref: np.ndarray, tol: float = TOL) -> int:
    """Greedy one-to-one matching of sorted 1-D onset lists within tol."""
    i = j = n = 0
    est, ref = np.sort(est), np.sort(ref)
    while i < len(est) and j < len(ref):
        d = est[i] - ref[j]
        if abs(d) <= tol:
            n += 1
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return n


def prf(tp: int, n_est: int, n_ref: int) -> tuple[float, float, float]:
    p = tp / n_est if n_est else (1.0 if n_ref == 0 else 0.0)
    r = tp / n_ref if n_ref else (1.0 if n_est == 0 else 0.0)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def class_counts(est: Events, ref: Events, tol: float = TOL) -> np.ndarray:
    """[C, 3] array of (tp, n_est, n_ref) per class."""
    out = np.zeros((N_CLASSES, 3), dtype=np.int64)
    for c in range(N_CLASSES):
        e, r = est.times[est.pads == c], ref.times[ref.pads == c]
        out[c] = (match_count(e, r, tol), len(e), len(r))
    return out


def lane_counts(est: Events, ref: Events, tol: float = TOL) -> np.ndarray:
    """Like class_counts but tom/cymbal merged per lane (5 lanes)."""
    lane = np.vectorize(lambda p: PAD_LANE[Pad(p)])
    el = lane(est.pads) if len(est) else est.pads
    rl = lane(ref.pads) if len(ref) else ref.pads
    out = np.zeros((5, 3), dtype=np.int64)
    for c in range(5):
        e, r = est.times[el == c], ref.times[rl == c]
        out[c] = (match_count(e, r, tol), len(e), len(r))
    return out


def micro_f1(counts: np.ndarray) -> float:
    tp, ne, nr = counts.sum(0)
    return prf(int(tp), int(ne), int(nr))[2]


# ---------------------------------------------------------------- playability
def playability_violations(ev: Events) -> dict[str, int]:
    """Count charting/physical rule violations in a set of events.

    - three_hands: >2 non-kick gems at the same instant
    - lane_clash: tom and cymbal on one lane at the same instant
    - hand_speed: same pad re-hit faster than 40 ms (beyond a 1/32 roll at 180 BPM)
    - kick_speed: single-pedal kick re-hit faster than 70 ms
    - flam_dup: same pad hit twice within 25 ms (a double detection, not a drummer)
    """
    v = {"three_hands": 0, "lane_clash": 0, "hand_speed": 0, "kick_speed": 0, "flam_dup": 0}
    if len(ev) == 0:
        return v
    ev = ev.sorted()
    for idx in _clusters(ev.times, 0.025):
        pads = [Pad(int(ev.pads[i])) for i in idx]
        hands = {p for p in pads if p != Pad.KICK}
        if len(hands) > 2:
            v["three_hands"] += 1
        lanes = [PAD_LANE[p] for p in hands]
        if len(lanes) != len(set(lanes)):
            v["lane_clash"] += 1
    for c in range(N_CLASSES):
        t = ev.times[ev.pads == c]
        if len(t) < 2:
            continue
        d = np.diff(t)
        v["flam_dup"] += int(np.sum(d < 0.025))
        if c == Pad.KICK:
            v["kick_speed"] += int(np.sum((d >= 0.025) & (d < 0.07)))
        else:
            v["hand_speed"] += int(np.sum((d >= 0.025) & (d < 0.04)))
    return v


def cymbal_ratio(ev: Events) -> float:
    if len(ev) == 0:
        return 0.0
    return float(np.mean([Pad(int(p)) in CYMBALS for p in ev.pads]))
