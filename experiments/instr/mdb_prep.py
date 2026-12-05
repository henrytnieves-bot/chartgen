"""MDB Drums (23 real tracks, real kits, true per-instrument labels) -> the same inputs our pipeline sees.

For each track, two conditions:
  sep    full mix -> Demucs htdemucs drum stem (what inference really gets)
  clean  the dataset's drum-only stem (upper bound without separation artefacts)
Writes $DATA/instruments/mdb_proc/<track>.npz with, per condition c in (sep, clean):
  feats_c [T,84] f16, act_c [T,5] f16 (ADTOF), env_c [T] f16, audio4k_c [T*40] f16
plus onset times / subclass labels, and the separated stem as $DATA/instruments/mdb_proc/stems/<track>.flac.

Usage: uv run python experiments/instr/mdb_prep.py
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, "experiments/heur_opt")
from chartgen import audio, config
from prep import adtof_act  # chunked ADTOF inference

ROOT = config.DATA_ROOT / "instruments"
SRC = ROOT / "mdb" / "MDB Drums"
OUT = ROOT / "mdb_proc"


def derived(mono: np.ndarray, tmp: Path) -> dict:
    feats = audio.features(mono)
    T = feats.shape[0]
    sf.write(tmp, mono, config.SAMPLE_RATE)
    y4 = audio.load_audio(tmp, sr=4000, mono=True)[0]
    a4 = np.zeros(T * 40, np.float32)
    a4[:min(len(y4), T * 40)] = y4[:T * 40]
    env = audio.onset_envelope(mono)
    e = np.zeros(T, np.float32)
    e[:min(T, len(env))] = env[:T]
    return {"feats": feats.astype(np.float16), "act": adtof_act(feats).astype(np.float16),
            "env": e.astype(np.float16), "audio4k": a4.astype(np.float16)}


def main():
    (OUT / "stems").mkdir(parents=True, exist_ok=True)
    names = sorted(p.name[:-len("_MIX.wav")] for p in (SRC / "audio" / "full_mix").glob("*_MIX.wav"))
    for i, n in enumerate(names):
        out = OUT / f"{n}.npz"
        if out.exists():
            continue
        t0 = time.time()
        mix = audio.load_audio(SRC / "audio" / "full_mix" / f"{n}_MIX.wav")
        sep = audio.separate(mix)["drums"]
        sf.write(OUT / "stems" / f"{n}.flac", sep.T, config.SAMPLE_RATE)
        clean = audio.load_audio(SRC / "audio" / "drum_only" / f"{n}_Drum.wav", mono=True)[0]
        tmp = OUT / "tmp.wav"
        arrays = {}
        for c, mono in (("sep", sep.mean(0)), ("clean", clean)):
            for k, v in derived(mono, tmp).items():
                arrays[f"{k}_{c}"] = v
        times, labs = [], []
        for line in open(SRC / "annotations" / "subclass" / f"{n}_subclass.txt"):
            p = line.split()
            if len(p) >= 2:
                times.append(float(p[0])); labs.append(p[1])
        np.savez_compressed(out, times=np.array(times), labels=np.array(labs), **arrays)
        tmp.unlink(missing_ok=True)
        print(f"[{i + 1}/{len(names)}] {n}: {mix.shape[1] / config.SAMPLE_RATE:.0f}s audio, {len(times)} onsets "
              f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
