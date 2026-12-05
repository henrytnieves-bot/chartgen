"""Linear tom fills: stop the model from stacking two toms on one hit unless it is confident in both.

Human drummers play fills one tom at a time. On the 150 tune_small human charts 15.9% of tom notes share a hit with another tom (never three);
the models stack toms on 41.6% (A) / 30.4% (B) of their tom notes, because the yellow/blue/green tom probabilities of one drum hit bleed into
each other. Only 10% of the model's stacked hits are matched by the same two toms in the human chart.
For a hit with several tom notes (same tick), p1 >= p2 >= ... being their probabilities and logit(p) = log(p / (1 - p)):
  KEEP BOTH  when the model is about equally sure of the two:  logit(p1) - logit(p2) <= both_gap  (and p2 >= both_p);
             a clearly weaker second tom is the bleed of the first one and is dropped
  else KEEP ONE   the more probable tom; if the two are within `tie` (logit) of each other, `tie_mode` decides:
             "prob"  keep the more probable one (default; the measured alternatives did not help, see below)
             "low"   keep the lower-pitched (green-most) one
             "next"  keep the one on the lane of the next tom hit within RUN_GAP seconds, else the more probable
  never more than two toms on a hit. Snares, cymbals and kicks are untouched (tom+snare share is not over-represented: A 12.2%, B 15.0% of
  tom notes vs 13.1% in the human charts).
Tuned on tune_small (experiments/post/toms_grid*.py). Fill-direction tie-breaks (stay on the lane of the neighbours, step down Y->B->G) were
measured and do not improve the F1 of the kept notes (see the report); `tie_mode` keeps them available.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .labels import Pad
from .post import Ctx, PNote, sort_notes

TOMS = (int(Pad.Y_TOM), int(Pad.B_TOM), int(Pad.G_TOM))
LANE = {int(Pad.Y_TOM): 0, int(Pad.B_TOM): 1, int(Pad.G_TOM): 2}
RUN_GAP = 0.40  # s: toms closer than this belong to one fill


@dataclass(frozen=True)
class Params:
    both_gap: float = 0.75  # keep two toms only if their logit probabilities differ by at most this
    both_p: float = 0.0  # ... and the weaker one has at least this probability
    tie: float = 0.0  # logit difference below which tie_mode chooses the survivor
    tie_mode: str = "prob"  # "prob" | "low" | "next"


PARAMS = Params()


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def apply(notes: list[PNote], ctx: Ctx, prm: Params = PARAMS) -> list[PNote]:
    by: dict[int, list[PNote]] = {}
    for n in notes:
        by.setdefault(n.tick, []).append(n)
    toms = [(tk, sorted((n for n in by[tk] if int(n.pad) in TOMS), key=lambda n: (-n.prob, int(n.pad)))) for tk in sorted(by)]
    toms = [(tk, v) for tk, v in toms if v]
    drop: set[tuple[int, int]] = set()
    for i, (tk, v) in enumerate(toms):
        if len(v) < 2:
            continue
        a, b = v[0], v[1]
        gap = _logit(a.prob) - _logit(b.prob)
        if gap <= prm.both_gap and b.prob >= prm.both_p:
            keep = [a, b]
        else:
            keep = [a]
            if gap < prm.tie and prm.tie_mode != "prob":
                if prm.tie_mode == "low":
                    keep = [max((n for n in v if _logit(a.prob) - _logit(n.prob) < prm.tie), key=lambda n: LANE[int(n.pad)])]
                elif prm.tie_mode == "next" and i + 1 < len(toms):
                    t0 = sum(n.time for n in v) / len(v)
                    nx = toms[i + 1][1]
                    if sum(n.time for n in nx) / len(nx) - t0 <= RUN_GAP:
                        nl = sum(LANE[int(n.pad)] for n in nx) / len(nx)
                        keep = [min((n for n in v if _logit(a.prob) - _logit(n.prob) < prm.tie), key=lambda n: (abs(LANE[int(n.pad)] - nl), -n.prob))]
        kept = {int(n.pad) for n in keep}
        drop.update((tk, int(n.pad)) for n in v if int(n.pad) not in kept)
    return sort_notes([n for n in notes if (n.tick, int(n.pad)) not in drop])
