"""Heuristic Expert -> Hard / Medium / Easy reduction.

The corpus contains human Hard/Medium/Easy tracks (stored in the .npz files), so this
can later be replaced by a learned reducer; these rules follow common charting
practice for Rock Band style drum reductions.
"""

from __future__ import annotations

from .charts import TickNote
from .labels import Pad
from .tempo import RES

HAND_PRIORITY = [Pad.SNARE, Pad.Y_CYM, Pad.G_CYM, Pad.B_CYM, Pad.Y_TOM, Pad.B_TOM, Pad.G_TOM]


def _by_tick(notes: list[TickNote]) -> dict[int, list[TickNote]]:
    out: dict[int, list[TickNote]] = {}
    for n in notes:
        out.setdefault(n.tick, []).append(n)
    return out


def reduce(notes: list[TickNote], level: str) -> list[TickNote]:
    step_hand = {"hard": RES // 4, "medium": RES // 2, "easy": RES}[level]
    step_kick = {"hard": RES // 2, "medium": RES, "easy": RES}[level]
    max_hands = {"hard": 2, "medium": 2, "easy": 1}[level]
    out: list[TickNote] = []
    last_hand_tick = -10**9
    for tick, group in sorted(_by_tick(notes).items()):
        hands = sorted((n for n in group if n.pad != Pad.KICK), key=lambda n: HAND_PRIORITY.index(n.pad))
        kick = [n for n in group if n.pad == Pad.KICK]
        keep_hands = []
        if hands and tick % step_hand == 0 and tick - last_hand_tick >= step_hand:
            keep_hands = hands[:max_hands]
            last_hand_tick = tick
        keep_kick = []
        if kick and tick % step_kick == 0:
            if level == "hard" or (level == "medium" and len(keep_hands) < 2) or (level == "easy" and not keep_hands):
                keep_kick = kick[:1]
        out += keep_hands + keep_kick
    return out
