"""Save drum-stem features and model probabilities for the user's test songs (diagnostics)."""
import sys, glob, os
sys.path.insert(0, "experiments")
import numpy as np, torch
from common import gpu_slot, predict
from chartgen import audio
from chartgen.model import load
O = "/Volumes/maxone/chartgen/post/testsongs/"
CK = {"A": "/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt", "B": "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt"}
for f in sorted(glob.glob("test_charts/*.mp3")):
    k = os.path.basename(f)[:20].replace(" ", "_")
    if os.path.exists(O + k + ".npz"): continue
    with gpu_slot(print):
        torch.manual_seed(0)
        st = audio.separate(audio.load_audio(f)); feats = audio.features(st["drums"].mean(0))
        P = {}
        for n, c in CK.items():
            m, ck = load(c, "mps"); P[n] = predict(m, feats, "mps").astype(np.float16)
    np.savez(O + k + ".npz", feats=feats.astype(np.float16), **{"P" + n: p for n, p in P.items()}); print("saved", k, feats.shape)
