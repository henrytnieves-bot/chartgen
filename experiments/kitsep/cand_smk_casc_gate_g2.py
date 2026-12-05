import sys; sys.path.insert(0, "experiments/kitsep")
import cand_synthmask_kitmask as _m
NAME = "synthmask_kitmask variant casc_gate_g2"; USES_GPU = False
separate_kit = _m.make({"net":"v1","gamma":2.0,"pre":"drumsep6_gate"})
