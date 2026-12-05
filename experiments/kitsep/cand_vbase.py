"""verification copy of the baseline (fresh key => fresh stems)"""
import numpy as np
NAME = "verify baseline"
USES_GPU = True
def separate_kit(wav, device, **kw):
    from chartgen import audio
    return audio.separate(wav, device=device)["drums"].astype(np.float32)
