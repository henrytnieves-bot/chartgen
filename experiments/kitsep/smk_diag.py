import sys, os
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf, torch
torch.set_num_threads(2)
import smk_lib as L, cand_synthmask_kitmask as C
R = "/Volumes/maxone/chartgen/kitsep/"
song = sys.argv[1]
base = sf.read(R + f"stems/{song}_drums.flac", dtype="float32")[0].T.copy()
net = C._net(sys.argv[2], "cpu")
mono = base.mean(0)[: 44100 * 60]
bands = [(0, 100), (100, 250), (250, 400), (400, 700), (700, 1025)]   # bins of 21.5 Hz
for chunk in (1024,):
    X, m = L.predict_mask(net, mono, "cpu", chunk=chunk, ctx=(64 if chunk > 256 else 16))
    mag = np.abs(X.numpy())[:1024]
    print("chunk", chunk, "mean mask per band", [round(float(m[a:b].mean()), 3) for a, b in bands],
          "energy-weighted", [round(float((m[a:b] * mag[a:b] ** 2).sum() / (mag[a:b] ** 2).sum()), 3) for a, b in bands])
