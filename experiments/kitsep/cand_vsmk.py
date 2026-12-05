"""verification: synthmask default CFG (net v2, gamma 2) with a FRESH stage-1 demucs cache"""
import sys
sys.path.insert(0, "experiments/kitsep")
import cand_synthmask_kitmask as m
m.CACHE = "/Volumes/maxone/chartgen/kitsep/verify/smk_stage1/"
NAME = "verify synthmask default"
USES_GPU = False
def separate_kit(wav, device, **kw):
    from chartgen import audio  # stage1 demucs needs a gpu slot
    import common
    with common.gpu_slot():
        return m.make()(wav, device)
