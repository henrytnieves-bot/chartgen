"""Shared types for chart post-processing (after decoding + quantisation, before difficulty reduction and writing).

Each stage is a module with   apply(notes: list[PNote], ctx: Ctx) -> list[PNote]   and must be pure (no file or GPU access),
deterministic, and must return notes sorted by (tick, pad). Stages may drop notes, add notes (set prob to the model
probability at that position, see Ctx.prob_at) and set PNote.dyn. Order used by infer.chart_song:
    post_snare  (ghost / phantom snares)  ->  post_streams  (regular hi-hat / ride patterns)  ->  post_play  (human playability)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import config
from .labels import Pad
from .tempo import RES, Grid

NORMAL, GHOST, ACCENT = 0, 1, 2


@dataclass(frozen=True)
class PNote:
    tick: int  # chart tick (RES ticks per beat)
    time: float  # seconds: the decoded onset time for model notes, the grid time for notes a stage added
    pad: Pad
    prob: float  # model probability of this pad at this onset (peak within +-2 frames)
    dyn: int = NORMAL  # NORMAL / GHOST / ACCENT (written as Clone Hero drum dynamics)

    def with_(self, **kw) -> "PNote":
        return replace(self, **kw)


@dataclass
class Ctx:
    probs: np.ndarray  # [T, 8] model probabilities at config.FPS frames per second
    feats: np.ndarray  # [T, 84] model input features of the separated drum stem
    drums_mono: np.ndarray  # separated drum stem, mono, config.SAMPLE_RATE
    grid: Grid
    thresholds: np.ndarray  # [8] decode thresholds of the checkpoint

    def tick_to_sec(self, tick) -> np.ndarray:
        k = np.arange(len(self.grid.knot_times), dtype=np.float64)
        b = np.asarray(tick, dtype=np.float64) / RES
        t = np.interp(b, k, self.grid.knot_times)
        last = self.grid.knot_times[-1] - self.grid.knot_times[-2]
        return np.where(b > k[-1], self.grid.knot_times[-1] + (b - k[-1]) * last, t)

    def prob_at(self, time: float, pad: int, radius: int = 2) -> float:
        """Peak model probability of `pad` within +-radius frames of `time`."""
        f = int(round(time * config.FPS))
        a, b = max(0, f - radius), min(len(self.probs), f + radius + 1)
        return float(self.probs[a:b, int(pad)].max()) if b > a else 0.0


def sort_notes(notes: list[PNote]) -> list[PNote]:
    return sorted(notes, key=lambda n: (n.tick, int(n.pad)))
