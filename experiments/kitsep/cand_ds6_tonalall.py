from drumsep6_core import separate_kit_cfg
NAME = "drumsep6 variant ds6_tonalall"
USES_GPU = False
CFG = dict(gate="none", tonal=1, tonal_stems=(1,2,3), fl_lo=-10, fl_hi=-5)
def separate_kit(wav, device, **kw):
    return separate_kit_cfg(wav, device, CFG)
