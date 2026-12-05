import sys, time, json, resource, numpy as np, soundfile as sf, torch
sys.path.insert(0, "experiments/kitsep")
import drumsep6_core as C
iid = sys.argv[1]; d = f"/Volumes/maxone/chartgen/kitsep/bench/dev/{iid}"
meta = json.load(open(d + "/meta.json"))
for n in ("mixperc", "mix"):
    w = sf.read(f"{d}/{n}.wav", dtype="float32")[0].T.copy()
    t = time.time(); kit, S = C.separate_kit_cfg(w, "mps", {}, return_parts=True); dt = time.time() - t
    print(n, f"{dt:.0f}s for {w.shape[1]/44100:.0f}s audio; rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e9:.2f}GB", flush=True)
    dr = C.demucs_drums(w, "mps")
    print(" energy ratio kit/drums", (kit**2).sum()/(dr**2).sum(), "per stem", [round(float((s**2).sum()/(dr**2).sum()),3) for s in S])
