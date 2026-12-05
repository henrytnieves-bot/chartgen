"""Real songs in test_charts/: Demucs stem (cached baseline flac from scout_stem.py) -> drumsep6 variants -> chart-model note counts per class.
Stems saved under /Volumes/maxone/chartgen/kitsep/stems/drumsep6_gate/real/. One MDX model at a time, 60 s windows (CPU)."""
import sys, os, json, numpy as np, soundfile as sf
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
from pathlib import Path
import drumsep6_core as C, common
from chartgen import audio
from chartgen.model import load
import cand_drumsep6_gate as F
ST = Path("/Volumes/maxone/chartgen/kitsep/stems"); OUT = ST / "drumsep6_gate" / "real"; OUT.mkdir(parents=True, exist_ok=True)
CK = "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt"
RANGES = [(104, 108), (96, 100), (24, 28), (136, 140), (196, 200), (224, 228)]
VARS = {"resum": dict(gate="none"), "final": F.CFG}
model, ck = load(CK, "cpu")
def notes(stem):
    pr = common.predict(model, audio.features(stem.mean(0)), "cpu"); ev = common.decode_fast(pr, ck["thresholds"])
    return np.asarray(ev.times), np.asarray(ev.pads).astype(int)
def cnt(t, p, a=None, b=None):
    m = np.ones(len(t), bool) if a is None else (t >= a) & (t < b)
    return np.bincount(p[m], minlength=8).tolist()
res = {}
for short in ("cruel", "hook", "bosstones"):
    d = sf.read(ST / f"{short}_drums.flac", dtype="float32", always_2d=True)[0].T.copy()
    r = {"dur": d.shape[1] / 44100}
    t, p = notes(d); r["baseline"] = {"full": cnt(t, p), "ranges": {f"{a}-{b}": cnt(t, p, a, b) for a, b in RANGES}}
    for v, cfg in VARS.items():
        f = OUT / f"{short}_{v}.flac"
        if not f.exists():
            k = C.separate_kit_cfg(d, "cpu", cfg, drums=d); sf.write(f, k.T, 44100, subtype="PCM_16")
        k = sf.read(f, dtype="float32", always_2d=True)[0].T
        t, p = notes(k); r[v] = {"full": cnt(t, p), "ranges": {f"{a}-{b}": cnt(t, p, a, b) for a, b in RANGES}}
    res[short] = r; print(short, json.dumps({k: (v["full"] if isinstance(v, dict) else v) for k, v in r.items()}), flush=True)
    json.dump(res, open(OUT / "counts.json", "w"), indent=1)
