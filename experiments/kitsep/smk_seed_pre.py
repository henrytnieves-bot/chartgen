"""Seed the stage-1 cache for cascades: smk_seed_pre.py <cand_key> <split>  (uses stems already produced by that candidate's bench run)."""
import sys, os, hashlib, numpy as np, soundfile as sf
R = "/Volumes/maxone/chartgen/kitsep/"; key, split = sys.argv[1], sys.argv[2]
C = R + "synthmask/stage1_cache/"; n = 0
for d in sorted(os.listdir(R + f"bench/{split}")):
    for tag, src in (("clean", "mix.wav"), ("perc", "mixperc.wav")):
        st = R + f"stems/{key}/{split}/{d}_{tag}.wav"
        if not os.path.exists(st): continue
        wav = sf.read(R + f"bench/{split}/{d}/{src}", dtype="float32")[0].T.copy()
        np.save(C + hashlib.md5(np.ascontiguousarray(wav).tobytes()).hexdigest() + f"_{key}.npy", sf.read(st, dtype="float32")[0].T.copy()); n += 1
print(key, split, "seeded", n)
