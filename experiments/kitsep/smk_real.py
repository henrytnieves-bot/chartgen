"""Apply a synthmask_kitmask setting to the three real songs (cached htdemucs drum stems from scout_stem.py) and compare chart-model
note counts per class vs the baseline stem.   .venv/bin/python experiments/kitsep/smk_real.py '<json cfg override>' [outname]"""
import json, os, sys
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2"); os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import numpy as np, soundfile as sf, torch
torch.set_num_threads(2)
import common
from chartgen import audio, config, model as cmodel
import cand_synthmask_kitmask as C

R = "/Volumes/maxone/chartgen/kitsep/"
over = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
out = sys.argv[2] if len(sys.argv) > 2 else "final"
SONGS = ["cruel", "hook", "bosstones"]
RANGES = [(104, 108), (96, 100), (24, 28), (136, 140), (196, 200), (224, 228), (28, 64), (140, 180)]
PADS = ["kick", "snare", "yT", "yC", "bT", "bC", "gT", "gC"]
m, ck = cmodel.load(str(config.DATA_ROOT / "instruments" / "ifull" / "full_s0_infer.pt"), "cpu")


def events(stem):
    probs = common.predict(m, audio.features(stem.mean(0)), "cpu", chunk=6000, overlap=200)
    ev = common.decode_fast(probs, ck["thresholds"])
    return np.asarray(ev.times, float), np.asarray(ev.pads, int)


def counts(t, p, a=None, b=None):
    s = np.ones(len(t), bool) if a is None else (t >= a) & (t < b)
    return [int(((p == c) & s).sum()) for c in range(8)]


os.makedirs(R + "stems/synthmask_kitmask/real", exist_ok=True)
res = {"cfg": over, "songs": {}}
sep = C.make(over)
for s in SONGS:
    base, sr = sf.read(R + f"stems/{s}_drums.flac", dtype="float32"); base = base.T.copy()
    assert sr == 44100
    f = R + f"stems/synthmask_kitmask/real/{s}_{out}.flac"
    if os.path.exists(f): kit = sf.read(f, dtype="float32")[0].T.copy()
    else:
        # stage-1 stem is the cached Demucs stem; feed it through the mask net directly
        import smk_lib as L
        c = C._cfg(over)
        net = C._net(c["net"], "cpu")
        kit = L.apply_mask(base, net, "cpu", {k: c[k] for k in ("gamma", "floor", "smooth", "bins_smooth")})
        sf.write(f, kit.T, sr)
    tb, pb = events(base); tk, pk = events(kit)
    d = {"len_s": base.shape[1] / sr, "base_total": counts(tb, pb), "kit_total": counts(tk, pk),
         "rms_ratio_db": float(10 * np.log10((kit ** 2).sum() / (base ** 2).sum()))}
    if s == "cruel":
        d["ranges"] = {f"{a}-{b}": {"base": counts(tb, pb, a, b), "kit": counts(tk, pk, a, b)} for a, b in RANGES}
    res["songs"][s] = d
    print(s, json.dumps(d), flush=True)
json.dump(res, open(R + f"results/smk_real_{out}.json", "w"), indent=1)
print("pads", PADS)
