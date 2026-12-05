"""key=larsnet_sum: Demucs drum stem -> LarsNet 5 kit-component masks -> re-sum only the kit components (tunable knobs).
Settings come from env LARSNET_CFG (JSON dict of larsnet_core.DEFAULT overrides; key "demucs": "htdemucs"|"htdemucs_ft")."""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import larsnet_core as lc  # noqa: E402

# FINAL = setting chosen on DEV (same as cand_ls_mix.py); LARSNET_CFG="{}" gives the untuned plain 5-stem sum
FINAL = {"gains": [1, 0.7, 1, 0.5, 1], "p": 2}
CFG = json.loads(os.environ["LARSNET_CFG"]) if "LARSNET_CFG" in os.environ else FINAL
NAME = "Demucs drum stem -> LarsNet kit-component masks -> re-sum kit stems " + json.dumps(CFG, sort_keys=True)
USES_GPU = False  # LarsNet runs on CPU; the Demucs step takes its own gpu_slot


def demucs_stem(wav, model="htdemucs", log=print):
    lc.CACHE.mkdir(parents=True, exist_ok=True)
    f = lc.CACHE / f"dem_{model}_{lc._hash(wav)}.npy"
    if f.exists():
        return np.load(f)
    import common
    from chartgen import audio
    with common.gpu_slot():
        d = audio.separate(wav, model=model, device="mps")["drums"].astype(np.float32)
    np.save(f, d)
    return d


def separate_kit(wav, device, **kw):
    cfg = dict(CFG)
    model = cfg.pop("demucs", "htdemucs")
    d = demucs_stem(wav, model)
    masks = lc.masks_cached(d)
    return lc.resum(d, masks, cfg)
