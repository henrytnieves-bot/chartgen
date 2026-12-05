import sys; sys.path.insert(0, "experiments/kitsep")
import cand_synthmask_kitmask as _m
NAME = "synthmask_kitmask variant g4"; USES_GPU = False
separate_kit = _m.make({"net":"v1","gamma":4.0})
