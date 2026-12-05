"""Pre-stage: demucs drum stems of every bench input (mixperc + mix) into the drumsep6 cache, one model in memory."""
import sys, soundfile as sf
sys.path.insert(0, "experiments/kitsep")
import drumsep6_core as C
from pathlib import Path
import numpy as np
for split in sys.argv[1:]:
    for d in sorted(Path("/Volumes/maxone/chartgen/kitsep/bench", split).glob("*")):
        for n in ("mixperc", "mix"):
            w = sf.read(d / f"{n}.wav", dtype="float32")[0].T.copy()
            C.demucs_drums(w, "mps"); print(split, d.name, n, flush=True)
