"""Run a larsnet_sum config on the 3 real songs' cached htdemucs drum stems; chart-model note counts per class vs the same baseline stem.
usage: ls_real.py '<cfg json>' <tag>   (uses stems/{cruel,hook,bosstones}_drums.flac from the scout; outputs under stems/larsnet_sum/real/)"""
import json, os, sys
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf, torch
import larsnet_core as lc, bench
from chartgen import audio, model as cmodel
import common
cfg = json.loads(sys.argv[1]); tag = sys.argv[2]
out = lc.ROOT / "stems" / "larsnet_sum" / "real"; out.mkdir(parents=True, exist_ok=True)
RANGES = [(104, 108), (96, 100), (24, 28), (136, 140), (196, 200), (224, 228), (28, 64), (140, 180)]
torch.set_num_threads(3)
m, ck = cmodel.load(str(bench.CKPT), "cpu")
def notes(stem):
    p = common.predict(m, audio.features(stem.mean(0)), "cpu", chunk=6000, overlap=200)
    ev = common.decode_fast(p, ck["thresholds"]); return np.asarray(ev.times, float), np.asarray(ev.pads, int)
def cnt(t, p, a=None, b=None):
    s = np.ones(len(t), bool) if a is None else (t >= a) & (t < b)
    return np.bincount(p[s], minlength=8).tolist()
res = {}
for name in ("cruel", "hook", "bosstones"):
    x, sr = sf.read(lc.ROOT / "stems" / f"{name}_drums.flac", dtype="float32"); x = x.T.copy()
    y = lc.resum(x, lc.masks_cached(x), cfg)
    sf.write(out / f"{name}_{tag}_drums.flac", y.T, sr)
    tb, pb = notes(x); tl, pl = notes(y)
    dur = x.shape[1] / sr
    r = {"dur": dur, "base": cnt(tb, pb), "larsnet": cnt(tl, pl), "energy_kept_db": float(10 * np.log10((y ** 2).sum() / (x ** 2).sum()))}
    if name == "cruel":
        r["ranges"] = {f"{a}-{b}": {"base": cnt(tb, pb, a, b), "larsnet": cnt(tl, pl, a, b)} for a, b in RANGES}
    res[name] = r
    print(name, json.dumps(r), flush=True)
json.dump(res, open(lc.ROOT / "results" / f"larsnet_real_{tag}.json", "w"), indent=1)
