"""Seed the stage-1 (Demucs drums) cache of cand_synthmask_kitmask from the baseline candidate's cached stems (identical computation)."""
import sys, os, hashlib, numpy as np, soundfile as sf
R = "/Volumes/maxone/chartgen/kitsep/"
C = R + "synthmask/stage1_cache/"; os.makedirs(C, exist_ok=True)
n = 0
for split in ("dev", "test"):
    for d in sorted(os.listdir(R + f"bench/{split}")):
        for tag, src in (("clean", "mix.wav"), ("perc", "mixperc.wav")):
            st = R + f"stems/baseline/{split}/{d}_{tag}.wav"
            if not os.path.exists(st): continue
            wav = sf.read(R + f"bench/{split}/{d}/{src}", dtype="float32")[0].T.copy()
            h = hashlib.md5(np.ascontiguousarray(wav).tobytes()).hexdigest() + "_demucs"
            np.save(C + h + ".npy", sf.read(st, dtype="float32")[0].T.copy()); n += 1
print("seeded", n)
