import sys, json, numpy as np, soundfile as sf
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "src")
import bench, drumsep6_core as C, torch
metas = bench.load_items("dev")
tot = {}
for m in metas:
    d = bench.ROOT/"bench"/"dev"/m["id"]
    wp = sf.read(d/"mixperc.wav", dtype="float32")[0].T.copy(); wc = sf.read(d/"mix.wav", dtype="float32")[0].T.copy()
    try:
        xp, xc = C.demucs_drums(wp,"mps"), C.demucs_drums(wc,"mps")
        Sp = C.mdx_stems(xp,"mdx_demucs").astype(np.float32); Sc = C.mdx_stems(xc,"mdx_demucs").astype(np.float32)
    except Exception as e: continue
    for p in m["perc"]:
        P = sf.read(d/f"perc_{p['instrument']}.wav", dtype="float32")[0].T
        mk = bench.win_mask(p["onsets"], P.shape[1])
        Pe = (P[:,mk]**2).sum()
        # energy of injected percussion as seen by demucs stem, and per mdx stem
        Ld = xp-xc; Ls = Sp-Sc
        row = [(Ld[:,mk]**2).sum()/Pe] + [(Ls[k][:,mk]**2).sum()/Pe for k in range(6)]
        tot.setdefault(p["group"] if "group" in p else p["instrument"], []).append(row)
        print(m["id"], p["instrument"], f"lvl {p['level_db']:.1f}", "demucs %.2f | kick %.3f snare %.3f toms %.3f hh %.3f ride %.3f crash %.3f" % tuple(row))
