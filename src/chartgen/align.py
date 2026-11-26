"""Chart <-> audio synchronisation check (in the spirit of ADTOF's automatic grooming).

A community chart is only a usable training label if its notes line up with the
drum hits in the audio. We estimate a global offset by cross-correlating the chart
note train with the drum-stem onset envelope, then measure (a) how many chart notes
land on an audio onset and (b) whether the best offset drifts across the song.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from . import config


@dataclass
class SyncReport:
    offset: float  # seconds to ADD to chart times to match the audio
    hit_rate: float  # fraction of chart onsets within tol of an audio onset
    drift: float  # max - min of per-segment offsets (seconds)
    corr: float  # peak normalised correlation
    ok: bool

    def asdict(self) -> dict:
        return asdict(self)


def _impulses(times: np.ndarray, n: int) -> np.ndarray:
    g = np.zeros(n, dtype=np.float32)
    idx = np.round(np.asarray(times) * config.FPS).astype(int)
    idx = idx[(idx >= 0) & (idx < n)]
    g[idx] = 1.0
    return gaussian_filter1d(g, 1.0)


def _xcorr_lag(env: np.ndarray, g: np.ndarray, max_lag: int, center: int = 0) -> tuple[float, float]:
    best, best_lag = -np.inf, 0
    vals = {}
    for lag in range(center - max_lag, center + max_lag + 1):
        if lag >= 0:
            a, b = env[lag:], g[: len(g) - lag] if lag else g
        else:
            a, b = env[: len(env) + lag], g[-lag:]
        m = min(len(a), len(b))
        v = float(np.dot(a[:m], b[:m]))
        vals[lag] = v
        if v > best:
            best, best_lag = v, lag
    # parabolic refinement to sub-frame resolution
    l, c, r = vals.get(best_lag - 1, best), best, vals.get(best_lag + 1, best)
    denom = l - 2 * c + r
    frac = 0.5 * (l - r) / denom if denom < 0 else 0.0
    norm = np.sqrt(np.dot(env, env) * np.dot(g, g)) + 1e-8
    return best_lag + frac, best / norm


def audio_onsets(env: np.ndarray, thresh: float = 0.08) -> np.ndarray:
    peaks = (env == maximum_filter1d(env, size=5)) & (env > thresh)
    return np.flatnonzero(peaks) / config.FPS


def check_sync(note_times: np.ndarray, env: np.ndarray, max_offset: float = 3.0, tol: float = 0.05,
               min_hit_rate: float = 0.75, max_drift: float = 0.035) -> SyncReport:
    onset_times = np.unique(np.round(note_times, 3))
    n = len(env)
    g = _impulses(onset_times, n)
    lag, corr = _xcorr_lag(env, g, int(max_offset * config.FPS))
    offset = lag / config.FPS

    shifted = onset_times + offset
    aud = audio_onsets(env)
    if len(aud) == 0 or len(shifted) == 0:
        return SyncReport(offset, 0.0, np.inf, corr, False)
    j = np.clip(np.searchsorted(aud, shifted), 1, len(aud) - 1)
    d = np.minimum(np.abs(aud[j] - shifted), np.abs(aud[j - 1] - shifted))
    hit_rate = float(np.mean(d <= tol))

    # Drift: re-estimate the offset on each third of the song around the global lag.
    seg_offsets = []
    for k in range(3):
        lo, hi = k * n // 3, (k + 1) * n // 3
        sel = onset_times[(onset_times * config.FPS >= lo) & (onset_times * config.FPS < hi)]
        if len(sel) < 30:
            continue
        mask = np.zeros(n, dtype=np.float32)
        mask[lo:hi] = 1
        sl, _ = _xcorr_lag(env * mask, _impulses(sel, n), 8, center=int(round(lag)))
        seg_offsets.append(sl / config.FPS)
    drift = float(np.ptp(seg_offsets)) if len(seg_offsets) >= 2 else 0.0

    ok = hit_rate >= min_hit_rate and drift <= max_drift
    return SyncReport(float(offset), hit_rate, drift, float(corr), bool(ok))
