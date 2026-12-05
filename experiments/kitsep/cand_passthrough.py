"""Sanity candidate: returns the input mix unchanged."""
NAME = "pass-through (input mix)"
USES_GPU = False


def separate_kit(wav, device, **kw):
    return wav.copy()
