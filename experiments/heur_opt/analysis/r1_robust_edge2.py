"""Random / noisy activation stress: candidate vs base violations."""
import sys, os, numpy as np
HO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HO)
import kit, best_r1, base
from chartgen.events import playability_violations
class View:
    def __init__(s, act, a4):
        s.act, s.audio4k = act, a4; s.n_frames = len(act); s.seconds = len(act)/100
with kit.cpu_slots(1):
    s = kit.songs("tune_small")[0]
    act0, a4 = s.act.copy(), s.audio4k.copy()
    rs = np.random.RandomState(0)
    for nm, act in [("random", rs.rand(*act0.shape).astype(np.float32)),
                    ("real+noise0.3", np.clip(act0 + 0.3*rs.rand(*act0.shape), 0, 1).astype(np.float32)),
                    ("real", act0)]:
        for mn, m in [("cand", best_r1), ("base", base)]:
            ev = m.predict(View(act, a4))
            print(nm, mn, len(ev), playability_violations(ev))
