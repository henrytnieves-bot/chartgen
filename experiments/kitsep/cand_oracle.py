"""Sanity candidate: returns the drum-only reference (bench passes ref=...)."""
NAME = "oracle (drum-only reference)"
USES_GPU = False
ORACLE = True


def separate_kit(wav, device, ref=None):
    return ref.copy()
