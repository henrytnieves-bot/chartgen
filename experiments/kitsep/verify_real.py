import os, sys, json
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf, torch
torch.set_num_threads(2)
import bench as B
R = "/Volumes/maxone/chartgen/kitsep/stems/"
for s in ["cruel", "hook", "bosstones"]:
    for tag, f in [("base", R + f"{s}_drums.flac"), ("smk_g2", R + f"synthmask_kitmask/real/{s}_v2_g2.flac"), ("smk_g1", R + f"synthmask_kitmask/real/{s}_v2_g1.flac"), ("ds6", R + f"drumsep6_gate/real/{s}_final.flac")]:
        x = sf.read(f, dtype="float32")[0].T.copy()
        ev = B.chart_events(x)
        c = np.bincount(np.asarray(ev.pads, int), minlength=8).tolist()
        print(s, tag, "rms %.4f" % np.sqrt((x ** 2).mean()), "notes", len(ev.times), "[k,s,yT,yC,bT,bC,gT,gC]", c, flush=True)
