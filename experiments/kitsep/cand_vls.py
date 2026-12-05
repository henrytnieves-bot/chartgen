"""verification: larsnet ls_mix with fresh caches"""
import sys
sys.path.insert(0, "experiments/kitsep")
import cand_larsnet_sum as base
from pathlib import Path
base.lc.CACHE = Path("/Volumes/maxone/chartgen/kitsep/verify/ls_cache")
NAME = "verify ls_mix"
USES_GPU = False
def separate_kit(wav, device, **kw):
    d = base.demucs_stem(wav, "htdemucs")
    return base.lc.resum(d, base.lc.masks_cached(d), {"gains": [1, .7, 1, .5, 1], "p": 2})
