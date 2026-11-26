"""Beat tracking -> Clone Hero tempo map, and onset quantisation to ticks."""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

from . import config

RES = 192  # ticks per quarter note
# Grids per beat, coarsest first: 8ths, 8th-triplets, 16ths, 16th-triplets, 32nds.
GRIDS = [2, 3, 4, 6, 8]
MAX_ERR = 0.07  # beats


@functools.lru_cache(maxsize=1)
def _beat_tracker(device: str):
    from beat_this.inference import Audio2Beats

    return Audio2Beats(checkpoint_path="final0", device=device, dbn=False)


def track_beats(mix: np.ndarray, sr: int = config.SAMPLE_RATE) -> tuple[np.ndarray, np.ndarray]:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"  # Beat This! is fast on CPU; MPS lacks some ops
    beats, downbeats = _beat_tracker(dev)(np.asarray(mix).mean(0), sr)
    return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)


@dataclass
class Grid:
    knot_times: np.ndarray  # time of tick 0, R, 2R, ...
    tempo_events: list[tuple[int, float]]  # (tick, bpm)
    ts_events: list[tuple[int, int, int]]  # (tick, num, den)

    def sec_to_beat(self, t: np.ndarray) -> np.ndarray:
        k = np.arange(len(self.knot_times), dtype=np.float64)
        b = np.interp(t, self.knot_times, k)
        last_ibi = self.knot_times[-1] - self.knot_times[-2]
        tail = t > self.knot_times[-1]
        b[tail] = k[-1] + (t[tail] - self.knot_times[-1]) / last_ibi
        return b


def repair_beats(beats: np.ndarray) -> np.ndarray:
    """Keep one metrical level for the whole song: drop beats that arrive much earlier
    than the song's dominant inter-beat interval (extra beats, or sections the tracker
    followed at double tempo) and fill gaps of ~k intervals (missed beats, half tempo).

    Songs with genuine >1.33x tempo changes are rare; those sections are re-expressed at
    the dominant level, which still plays identically in Clone Hero."""
    b = np.sort(np.asarray(beats, dtype=np.float64))
    if len(b) < 8:
        return b
    m = float(np.median(np.diff(b)))
    out = [b[0]]
    for t in b[1:]:
        d = t - out[-1]
        if d < 0.75 * m:
            continue
        k = int(round(d / m))
        if k >= 2 and abs(d / k - m) < 0.25 * m:
            out.extend(out[-1] + d * np.arange(1, k) / k)
        out.append(t)
    return np.asarray(out)


def segment_tempo(beats: np.ndarray, tol: float = 0.03, min_len: int = 4) -> np.ndarray:
    """Piecewise-constant tempo: greedily grow segments while a straight line fits
    every beat in the segment within tol seconds; return the fitted beat times."""
    n = len(beats)
    fitted = beats.astype(np.float64).copy()
    i = 0
    while i < n - 1:
        j, best = min(i + min_len, n), None
        while j <= n:
            k = np.arange(j - i)
            a, c = np.polyfit(k, beats[i:j], 1)
            if np.max(np.abs(beats[i:j] - (c + a * k))) > tol and best is not None:
                break
            best = (j, a, c)
            j += 1
        j, a, c = best
        fit = c + a * np.arange(j - i)
        if i > 0:  # shared boundary beat: average the two fits
            fit[0] = 0.5 * (fit[0] + fitted[i])
        fitted[i:j] = fit
        i = j - 1 if j < n else n
    return fitted


def smooth_bars(beats_per_bar: np.ndarray, min_run: int = 2) -> np.ndarray:
    """Median-filter bar lengths and drop time-signature runs shorter than min_run bars."""
    from scipy.signal import medfilt

    if len(beats_per_bar) < 3:
        return beats_per_bar
    m = medfilt(beats_per_bar.astype(float), 5 if len(beats_per_bar) >= 5 else 3).astype(int)
    out = m.copy()
    i = 0
    while i < len(m):
        j = i
        while j < len(m) and m[j] == m[i]:
            j += 1
        if j - i < min_run and i > 0:
            out[i:j] = out[i - 1]
        i = j
    return out


def build_grid(beats: np.ndarray, downbeats: np.ndarray, song_end: float) -> Grid:
    beats = np.sort(beats[beats >= 0])
    if len(beats) < 8:  # nothing trackable: 120 BPM grid
        beats = np.arange(0.5, song_end, 0.5)
    beats = segment_tempo(repair_beats(beats))
    med = float(np.median(np.diff(beats)))

    # Extrapolate back so the first knot after time 0 is within one beat, but not tiny.
    first_ibi = beats[1] - beats[0]
    while beats[0] - first_ibi > 0:
        beats = np.insert(beats, 0, beats[0] - first_ibi)
    if beats[0] < 0.25 * med:
        beats = beats[1:]
    # extend past the end so every note has a beat after it
    while beats[-1] < song_end + med:
        beats = np.append(beats, beats[-1] + (beats[-1] - beats[-2]))

    knots = np.concatenate([[0.0], beats])
    tempo_events: list[tuple[int, float]] = []
    for i in range(len(knots) - 1):
        bpm = round(60.0 / (knots[i + 1] - knots[i]), 3)
        if not tempo_events or abs(tempo_events[-1][1] - bpm) > 1e-3:
            tempo_events.append((i * RES, bpm))

    # Time signatures from downbeat spacing (beats per bar), smoothed.
    beat_idx = np.unique(np.searchsorted(knots, np.sort(downbeats) - 0.25 * med))
    ts_events = [(0, 4, 4)]
    if len(beat_idx) >= 3:
        bars = smooth_bars(np.diff(beat_idx))
        for i, n in enumerate(bars):
            if 2 <= n <= 7 and n != ts_events[-1][1]:
                ts_events.append((int(beat_idx[i]) * RES, int(n), 4))
    return Grid(knots, tempo_events, ts_events)


def quantize(times: np.ndarray, pads: np.ndarray, grid: Grid) -> np.ndarray:
    """Seconds -> ticks. Per beat, choose the coarsest grid that fits every note
    in that beat within MAX_ERR without merging two same-pad notes."""
    if len(times) == 0:
        return np.zeros(0, dtype=np.int64)
    b = grid.sec_to_beat(np.asarray(times, dtype=np.float64))
    beat_no = np.floor(b).astype(int)
    ticks = np.zeros(len(b), dtype=np.int64)
    for k in np.unique(beat_no):
        sel = np.flatnonzero(beat_no == k)
        frac = b[sel] - k
        best = None
        for g in GRIDS:
            q = np.round(frac * g) / g
            err = np.abs(q - frac)
            tk = np.round((k + q) * RES).astype(np.int64)
            collide = len({(t, int(pads[i])) for t, i in zip(tk, sel)}) < len(sel)
            cand = (float(err.max()), g, tk)
            if not collide and err.max() <= MAX_ERR:
                best = cand
                break
            if best is None or (not collide and cand[0] < best[0]):
                best = cand
        ticks[sel] = best[2]
    return ticks
