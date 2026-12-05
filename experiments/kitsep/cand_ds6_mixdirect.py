from drumsep6_core import separate_kit_cfg
NAME = "drumsep6 variant ds6_mixdirect"
USES_GPU = False
CFG = dict(source="mix", gate="none")
def separate_kit(wav, device, **kw):
    return separate_kit_cfg(wav, device, CFG)
