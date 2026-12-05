import sys; sys.path.insert(0, "experiments/kitsep")
import cand_synthmask_kitmask as _m
NAME = "synthmask_kitmask variant v2g3"; USES_GPU = False
separate_kit = _m.make({"net":"v2","gamma":3.0})
