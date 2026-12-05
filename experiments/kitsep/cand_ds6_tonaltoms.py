from drumsep6_core import separate_kit_cfg
NAME = "drumsep6 variant ds6_tonaltoms"
USES_GPU = False
CFG = dict(gate="cover", lo=0.7, hi=1.0, floor=0.0, tonal=1, tonal_stems=(2,), pitch=1, c_lo=180, c_hi=300, pitch_floor=0.0)
def separate_kit(wav, device, **kw):
    return separate_kit_cfg(wav, device, CFG)
