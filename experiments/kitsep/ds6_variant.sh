#!/bin/bash
# usage: ds6_variant.sh <key> '<python dict of cfg>'   -> writes cand_<key>.py
cat > experiments/kitsep/cand_$1.py <<PY
from drumsep6_core import separate_kit_cfg
NAME = "drumsep6 variant $1"
USES_GPU = False
CFG = dict($2)
def separate_kit(wav, device, **kw):
    return separate_kit_cfg(wav, device, CFG)
PY
