"""Prototype CY->b/g rules based on neighbour gaps. Full tune F1."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def R(d): return Events(d["ref"][0], d["ref"][1].astype(np.int8))
def F(fn, ds=D):
    cc = 0
    for d in ds:
        t, p, pr = d["post"]; p2 = fn(d, t, p.copy(), pr)
        cc = cc + class_counts(Events(t, p2.astype(np.int8)), R(d))
    return round(micro_f1(cc), 4), [round(prf(*cc[c])[2], 3) for c in (3, 5, 7)]
def rule(unit_beats, thr, mode="min", kick_bonus=0.0, base_rule=False):
    def f(d, t, p, pr):
        cy = np.nonzero((p == 5) | (p == 7))[0]
        if len(cy) < 2: return p
        ct = t[cy]
        unit = np.median(np.diff(d["beats"])) if unit_beats else 1.0
        gp = np.r_[99, np.diff(ct)] / unit; gn = np.r_[np.diff(ct), 99] / unit
        g = np.minimum(gp, gn) if mode == "min" else np.maximum(gp, gn) if mode == "max" else (gp+gn)/2
        crash = g >= thr
        if kick_bonus:
            kt = t[p == 0]
            hk = np.array([np.any(np.abs(kt - x) <= .03) for x in ct])
            crash = crash | (hk & (g >= thr*kick_bonus))
        p[cy] = np.where(crash, 7, 5)
        return p
    return f
print("base", F(lambda d,t,p,pr: p))
for thr in [0.4, 0.55, 0.7, 0.9]:
    for mode in ["min", "max"]:
        print("oracle-beats", mode, thr, F(rule(True, thr, mode)))
for thr in [0.3, 0.45, 0.6, 0.8]:
    print("seconds min", thr, F(rule(False, thr, "min")))
for kb in [0.5, 0.75]:
    print("beats min .7 kick bonus", kb, F(rule(True, 0.7, "min", kb)))
