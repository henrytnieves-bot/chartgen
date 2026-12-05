"""ENST-Drums minus-one tracks -> the inputs our pipeline sees (same layout as mdb_prep.py).

Full mix = wet_mix (the dataset's processed drum mix: EQ, compression, light reverb, limiter. The unprocessed dry_mix sits 15-25 dB below the accompaniment at unit gain, which buries the drums) + accompaniment (stereo), summed at unit
gain (peak-normalised only if the sum would clip). Demucs htdemucs drum stem = condition "sep"; the wet drum mix alone = "clean".
Tracks: every file whose name contains "minus-one" (real minus-one CD backing, and MIDI-generated backing).
Writes $DATA/instruments/enst/proc/<dN_file>.npz (feats/act/env/audio4k per condition + times, labels) and proc/stems/*.flac.

Usage: CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/enst_prep.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/heur_opt")
from chartgen import audio, config
from common import gpu_slot
from mdb_prep import derived

ROOT = config.DATA_ROOT / "instruments" / "enst"
SRC = ROOT / "ex" / "ENST-drums-public"
OUT = ROOT / "proc"


def main():
    (OUT / "stems").mkdir(parents=True, exist_ok=True)
    items = sorted((d.name, p) for d in SRC.glob("drummer_*") for p in (d / "annotation").glob("*minus-one*.txt"))
    for i, (dr, ann) in enumerate(items):
        name = f"d{dr[-1]}_{ann.stem}"
        out = OUT / f"{name}.npz"
        if out.exists():
            continue
        t0 = time.time()
        wet = audio.load_audio(SRC / dr / "audio" / "wet_mix" / f"{ann.stem}.wav")
        acc = audio.load_audio(SRC / dr / "audio" / "accompaniment" / f"{ann.stem}.wav")
        n = min(wet.shape[1], acc.shape[1])
        mix = wet[:, :n] + acc[:, :n]
        mix /= max(1.0, float(np.abs(mix).max()))
        with gpu_slot(print):
            sep = audio.separate(mix)["drums"]
        sf.write(OUT / "stems" / f"{name}.flac", sep.T, config.SAMPLE_RATE)
        tmp = OUT / f"tmp_{name}.wav"
        arrays = {}
        for c, mono in (("sep", sep.mean(0)), ("clean", wet[:, :n].mean(0))):
            for k, v in derived(mono, tmp).items():
                arrays[f"{k}_{c}"] = v
        times, labs = [], []
        for line in open(ann):
            p = line.split()
            if len(p) >= 2:
                times.append(float(p[0])); labs.append(p[1])
        np.savez_compressed(out, times=np.array(times), labels=np.array(labs), **arrays)
        tmp.unlink(missing_ok=True)
        print(f"[{i + 1}/{len(items)}] {name}: {n / config.SAMPLE_RATE:.0f}s, {len(times)} onsets, "
              f"wet rms {np.sqrt((wet[:, :n] ** 2).mean()):.3f} acc rms {np.sqrt((acc[:, :n] ** 2).mean()):.3f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
