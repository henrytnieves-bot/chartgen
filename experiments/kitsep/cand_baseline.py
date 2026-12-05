"""Current pipeline: chartgen.audio.separate (htdemucs) drums stem."""
import numpy as np
NAME = "htdemucs drums stem (current chartgen pipeline)"
USES_GPU = True


def separate_kit(wav, device, **kw):
    from chartgen import audio
    return audio.separate(wav, device=device)["drums"].astype(np.float32)
