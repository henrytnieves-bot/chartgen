"""verification: drumsep6_gate default with FRESH raw-output cache"""
import sys
sys.path.insert(0, "experiments/kitsep")
import drumsep6_core as c
c.CACHE = c.Path("/Volumes/maxone/chartgen/kitsep/verify/ds6_cache")
import cand_drumsep6_gate as g
NAME = "verify drumsep6_gate"
USES_GPU = False
def separate_kit(wav, device, **kw):
    return g.separate_kit(wav, device)
