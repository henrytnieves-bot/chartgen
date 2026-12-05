"""Copy the baseline htdemucs drum stems into the larsnet demucs cache (same function, same inputs), keyed by input-wav hash."""
import sys, json
from pathlib import Path
sys.path.insert(0, "experiments/kitsep")
import numpy as np, soundfile as sf
import larsnet_core as lc
R = lc.ROOT
lc.CACHE.mkdir(parents=True, exist_ok=True)
for split in ("dev", "test"):
    for d in sorted((R / "bench" / split).glob("*/meta.json")):
        iid = d.parent.name
        for tag, fn in (("clean", "mix.wav"), ("perc", "mixperc.wav")):
            wav = sf.read(d.parent / fn, dtype="float32")[0].T.copy()
            s = R / "stems" / "baseline" / split / f"{iid}_{tag}.wav"
            x = sf.read(s, dtype="float32")[0].T.copy()
            np.save(lc.CACHE / f"dem_htdemucs_{lc._hash(wav)}.npy", x)
print("ok")
