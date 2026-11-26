"""RL reward: agreement with the human chart + agreement with the audio - rule violations.

R = w_chart * F1(sample, human chart)            (labelled data only)
  + w_audio * F(sample onsets, drum-stem onsets)  (works on unlabelled songs too)
  - w_play  * violations / max(1, n_events)       (heuristic charting rules)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .align import audio_onsets
from .events import Events, class_counts, match_count, micro_f1, playability_violations, prf

PLAY_WEIGHTS = {"three_hands": 1.0, "lane_clash": 1.0, "hand_speed": 0.5, "kick_speed": 0.5, "flam_dup": 1.0}


@dataclass
class RewardWeights:
    chart: float = 1.0
    audio: float = 0.3
    play: float = 2.0


def audio_agreement(ev: Events, env: np.ndarray, strong: float = 0.25) -> float:
    """F-measure between predicted onsets (any class) and strong drum-stem onsets."""
    aud = audio_onsets(env, thresh=strong)
    est = np.unique(np.round(ev.times, 2))
    tp = match_count(est, aud, tol=0.03)
    return prf(tp, len(est), len(aud))[2]


def reward(ev: Events, env: np.ndarray, ref: Events | None, w: RewardWeights) -> tuple[float, dict]:
    parts = {}
    total = 0.0
    if ref is not None:
        parts["chart_f1"] = micro_f1(class_counts(ev, ref))
        total += w.chart * parts["chart_f1"]
    parts["audio_f"] = audio_agreement(ev, env)
    total += w.audio * parts["audio_f"]
    v = playability_violations(ev)
    pen = sum(PLAY_WEIGHTS[k] * n for k, n in v.items()) / max(1, len(ev))
    parts["play_pen"] = pen
    total -= w.play * pen
    return total, parts
