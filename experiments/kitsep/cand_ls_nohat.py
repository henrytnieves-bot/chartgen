import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import cand_larsnet_sum as base
CFG = json.loads('{"gains":[1,1,1,0,1]}')
NAME = "larsnet_sum variant ls_nohat " + json.dumps(CFG, sort_keys=True)
USES_GPU = False
def separate_kit(wav, device, **kw):
    cfg = dict(CFG); model = cfg.pop("demucs", "htdemucs")
    d = base.demucs_stem(wav, model)
    return base.lc.resum(d, base.lc.masks_cached(d), cfg)
