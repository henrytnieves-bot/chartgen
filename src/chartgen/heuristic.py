"""Heuristic baseline: pretrained 5-class ADTOF + rules for pro-drums lanes.

- BD -> kick, SD -> snare, HH -> yellow cymbal
- CY -> blue cymbal (ride) when hits are dense and the hi-hat is silent, else green (crash)
- TT -> yellow / blue / green tom by the pitch of the hit, ranked within the song
"""

from __future__ import annotations

import functools

import numpy as np
import torch

from . import audio, config
from .events import Events, resolve_conflicts
from .labels import Pad


@functools.lru_cache(maxsize=1)
def _adtof():
    from adtof_pytorch import create_frame_rnn_model, get_default_weights_path, load_pytorch_weights

    m = load_pytorch_weights(create_frame_rnn_model(84), get_default_weights_path(), strict=False)
    return m.eval()


def adtof_activations(feats: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return _adtof()(torch.from_numpy(feats[None, :, :, None].astype(np.float32)))[0].numpy()


def _peaks(act: np.ndarray, th: float) -> np.ndarray:
    from adtof_pytorch.post_processing import NotePeakPickingProcessor

    pp = NotePeakPickingProcessor(threshold=th, pre_avg=0.1, post_avg=0.01, pre_max=0.02, post_max=0.01,
                                  combine=0.02, fps=config.FPS)
    return np.array([t for t, _ in pp.process(act)])


def tom_pitch(drums_mono: np.ndarray, t: float, sr: int = config.SAMPLE_RATE) -> float:
    """Dominant frequency (60-600 Hz) in the 80 ms after a hit."""
    a = int(t * sr)
    seg = drums_mono[a:a + int(0.08 * sr)]
    if len(seg) < 512:
        return 0.0
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=8192))
    f = np.fft.rfftfreq(8192, 1 / sr)
    band = (f >= 60) & (f <= 600)
    return float(f[band][np.argmax(spec[band])])


def heuristic_events(drums_mono: np.ndarray, feats: np.ndarray | None = None) -> Events:
    from adtof_pytorch.post_processing import FRAME_RNN_THRESHOLDS

    feats = audio.features(drums_mono) if feats is None else feats.astype(np.float32)
    act = adtof_activations(feats)
    hits = {k: _peaks(act[:, k], FRAME_RNN_THRESHOLDS[k]) for k in range(5)}
    times, pads = [], []

    def add(ts, pad):
        times.extend(ts)
        pads.extend([pad] * len(ts))

    add(hits[0], Pad.KICK)
    add(hits[1], Pad.SNARE)
    add(hits[3], Pad.Y_CYM)

    hh = hits[3]
    for t in hits[4]:
        near_cy = np.sum(np.abs(hits[4] - t) <= 1.0)
        near_hh = np.sum(np.abs(hh - t) <= 1.0)
        add([t], Pad.B_CYM if near_cy >= 4 and near_hh <= 1 else Pad.G_CYM)

    toms = hits[2]
    if len(toms):
        pitch = np.array([tom_pitch(drums_mono, t) for t in toms])
        if len(toms) >= 6 and np.ptp(pitch) > 15:
            lo, hi = np.quantile(pitch, [1 / 3, 2 / 3])
        else:
            lo = hi = np.median(pitch)
        for t, f in zip(toms, pitch):
            add([t], Pad.Y_TOM if f > hi else Pad.G_TOM if f < lo else Pad.B_TOM)

    times = np.asarray(times)
    pads = np.asarray(pads, dtype=np.int8)
    frame = np.clip(np.round(times * config.FPS).astype(int), 0, len(act) - 1)
    adtof_col = np.array([{0: 0, 1: 1, 3: 3}.get(int(p), 2 if p in (Pad.Y_TOM, Pad.B_TOM, Pad.G_TOM) else 4)
                          for p in pads], dtype=int)
    probs = act[frame, adtof_col] if len(times) else np.zeros(0)
    return resolve_conflicts(Events(times, pads, probs).sorted())
