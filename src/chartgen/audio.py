"""Audio: stem mixing, Demucs separation, model features, onset envelopes."""

from __future__ import annotations

import functools
import random
import subprocess
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

from . import config

AUDIO_EXT = {".ogg", ".opus", ".mp3", ".wav", ".flac", ".m4a"}
SEPARATE_SEED = 0
SKIP_STEMS = {"preview", "crowd"}


def audio_stems(folder: Path) -> list[Path]:
    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in AUDIO_EXT and p.stem.lower() not in SKIP_STEMS
    )


def mix_to_wav(stems: list[Path], out: Path, sr: int = config.SAMPLE_RATE) -> Path:
    """Sum every stem (no normalisation) into one stereo float wav."""
    if not stems:
        raise ValueError("no audio stems")
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y"]
    for s in stems:
        cmd += ["-i", str(s)]
    if len(stems) > 1:
        cmd += ["-filter_complex", f"amix=inputs={len(stems)}:normalize=0:duration=longest"]
    cmd += ["-ac", "2", "-ar", str(sr), "-c:a", "pcm_f32le", str(out)]
    subprocess.run(cmd, check=True)
    return out


def load_audio(path: Path, sr: int = config.SAMPLE_RATE, mono: bool = False) -> np.ndarray:
    """Decode anything ffmpeg can read -> float32 [channels, samples]."""
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
           "-f", "f32le", "-ac", "1" if mono else "2", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    x = np.frombuffer(raw, dtype=np.float32)
    return x[None] if mono else x.reshape(-1, 2).T.copy()


def encode(wav: np.ndarray, out: Path, sr: int = config.SAMPLE_RATE, codec: str | None = None) -> Path:
    """Write [channels, samples] float audio with ffmpeg (opus/vorbis by extension)."""
    ch = wav.shape[0]
    codec = codec or {".ogg": "libopus", ".opus": "libopus", ".wav": "pcm_f32le"}[out.suffix]
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "f32le", "-ac", str(ch),
           "-ar", str(sr), "-i", "-", "-c:a", codec]
    if codec == "libopus":
        cmd += ["-b:a", "128k" if ch > 1 else "96k"]
    cmd.append(str(out))
    subprocess.run(cmd, check=True, input=np.ascontiguousarray(wav.T, dtype=np.float32).tobytes())
    return out


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@functools.lru_cache(maxsize=2)
def _separator(model: str, device: str):
    from demucs.api import Separator

    return Separator(model=model, device=device, progress=False)


def separate(wav: np.ndarray, sr: int = config.SAMPLE_RATE, model: str = "htdemucs",
             device: str | None = None) -> dict[str, np.ndarray]:
    """Demucs 4-stem separation -> {'drums','bass','other','vocals'} at `sr`."""
    sep = _separator(model, device or best_device())
    # Demucs draws its random time shifts from Python's global `random`; seed it (and restore the caller's state)
    # so separating the same audio twice gives the same stems.
    state = random.getstate()
    random.seed(SEPARATE_SEED)
    try:
        _, stems = sep.separate_tensor(torch.from_numpy(wav), sr)
    finally:
        random.setstate(state)
    out = {}
    for k, v in stems.items():
        v = v.cpu().numpy()
        if sep.samplerate != sr:
            v = librosa.resample(v, orig_sr=sep.samplerate, target_sr=sr)
        out[k] = v.astype(np.float32)
    return out


@functools.lru_cache(maxsize=1)
def _adtof_processor():
    from adtof_pytorch.audio import create_adtof_processor

    return create_adtof_processor()


def features(mono: np.ndarray) -> np.ndarray:
    """ADTOF-compatible log-filtered spectrogram: [frames, 84] float32 at 100 fps."""
    p = _adtof_processor()
    spec = p.compute_stft(np.asarray(mono, dtype=np.float32).reshape(-1))
    return p.apply_filterbank(spec).T.astype(np.float32)


def onset_envelope(mono: np.ndarray, sr: int = config.SAMPLE_RATE) -> np.ndarray:
    """Spectral-flux onset strength at 100 fps, normalised to [0, 1]."""
    env = librosa.onset.onset_strength(y=np.asarray(mono).reshape(-1), sr=sr, hop_length=config.HOP,
                                       n_fft=2048, lag=1, max_size=3)
    env = env / (np.percentile(env, 99.5) + 1e-8)
    return np.clip(env, 0, 1).astype(np.float32)
