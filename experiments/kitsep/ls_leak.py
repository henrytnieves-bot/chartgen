"""Per-stem leakage of injected percussion through each LarsNet stem (DEV/TEST report). usage: ls_leak.py <split> '<cfg json>'"""
import json, os, sys
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf
import bench, larsnet_core as lc
split = sys.argv[1]; cfg = json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
rows = {s: [] for s in lc.STEMS + ["SUM"]}
byinst = {}
for m in bench.load_items(split):
    d = bench.ROOT / "bench" / split / m["id"]
    ws = {t: sf.read(d / fn, dtype="float32")[0].T.copy() for t, fn in (("clean", "mix.wav"), ("perc", "mixperc.wav"))}
    xs = {t: np.load(lc.CACHE / f"dem_htdemucs_{lc._hash(w)}.npy") for t, w in ws.items()}
    yc, sc = lc.resum(xs["clean"], lc.masks_cached(xs["clean"]), cfg, True)
    yp, sp = lc.resum(xs["perc"], lc.masks_cached(xs["perc"]), cfg, True)
    kit = np.asarray(m["kit_times"], float)
    for p in m["perc"]:
        P = sf.read(d / f"perc_{p['instrument']}.wav", dtype="float32")[0].T
        o = np.asarray(p["onsets"], float)
        masked = np.array([bool(((kit >= t - 0.03) & (kit <= t + 0.10)).any()) for t in o])
        o = o[~masked]
        if len(o) == 0: continue
        w = bench.win_mask(o, P.shape[1])
        ep = (P[:, w] ** 2).sum()
        for s in lc.STEMS:
            e = ((sp[s] - sc[s])[:, w] ** 2).sum(); rows[s].append(bench.db(ep, e)); byinst.setdefault(p["instrument"], {}).setdefault(s, []).append(bench.db(ep, e))
        rows["SUM"].append(bench.db(ep, ((yp - yc)[:, w] ** 2).sum())); byinst.setdefault(p["instrument"], {}).setdefault("SUM", []).append(rows["SUM"][-1])
print("rejection dB of injected percussion per LarsNet stem (higher = less leaked into that stem), mean over instrument entries:")
for s, v in rows.items(): print(f"  {s:8s} {np.mean(v):6.2f}  n={len(v)}")
print("by instrument (SUM / kick snare toms hihat cymbals):")
for k, v in sorted(byinst.items()): print(f"  {k:10s}", " ".join(f"{np.mean(v[s]):6.1f}" for s in ["SUM"] + lc.STEMS))
