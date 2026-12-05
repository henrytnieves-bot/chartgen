import sys; sys.path.insert(0, "experiments/kitsep")
import cand_synthmask_kitmask as _m
NAME = "synthmask_kitmask variant v2casc_gate"; USES_GPU = False
separate_kit = _m.make({"net":"v2","gamma":2.0,"pre":"drumsep6_gate"})
