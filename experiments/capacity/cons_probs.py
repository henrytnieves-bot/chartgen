"""Model probabilities (A, B, S) for the paired songs' cache features. GPU only inside gpu_slot, chunked."""
import sys, pickle, os
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
import numpy as np, torch
from common import gpu_slot, Corpus, predict
from chartgen.model import load
OUT = "/Volumes/maxone/chartgen/capacity/cons/"
CK = {"A": "/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt", "B": "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt",
      "S": "/Volumes/maxone/chartgen/checkpoints/sft_big.pt"}
units = pickle.load(open(OUT + "units.pkl", "rb"))["units"]
c = Corpus(); by = {s["md5"]: s for s in c.songs}
md5s = sorted({u["md5"] for u in units})
with gpu_slot(print):
    torch.manual_seed(0)
    for n, p in CK.items():
        f = OUT + f"probs_{n}.npz"
        if os.path.exists(f): continue
        m, ck = load(p, "mps"); P = {}
        for k in md5s: P[k] = predict(m, c.song_feats(by[k]), "mps").astype(np.float16)
        np.savez(f, **P); print("saved", n, len(P), flush=True); del m
