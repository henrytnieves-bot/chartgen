"""HH/CY simultaneous detections: dedupe rules, relabel HH->CY lane when coincident."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def R(d): return Events(d["ref"][0], d["ref"][1].astype(np.int8))
def F(fn):
    cc = 0
    for d in D:
        t, p, pr = d["pre"]; t2, p2 = fn(d, t, p.copy(), pr)
        cc = cc + class_counts(Events(t2, p2.astype(np.int8)), R(d))
    return round(micro_f1(cc), 4), [round(prf(*cc[c])[2], 3) for c in (3, 5, 7)]
def near(x, arr, tol):
    if not len(arr): return np.zeros(len(x), bool)
    arr = np.sort(arr); i = np.searchsorted(arr, x); l = arr[np.clip(i-1, 0, len(arr)-1)]; r = arr[np.clip(i, 0, len(arr)-1)]
    return np.minimum(np.abs(x-l), np.abs(x-r)) <= tol
import chartgen.events as ce
def post(t, p, pr):
    ev = Events(t, p.astype(np.int8), pr).sorted(); ev = ce.resolve_conflicts(ev); return ev.times, ev.pads
def mk(mode, tol):
    def f(d, t, p, pr):
        hh = p == 3; cy = (p == 5) | (p == 7)
        co = hh & near(t, t[cy], tol)
        keep = np.ones(len(t), bool)
        if mode == "drop_hh": keep[co] = False
        elif mode == "to_cy_lane":   # hat coincident with ride/crash: drop the HH if its prob lower than CY, else drop CY
            ci = np.nonzero(cy)[0]
            for i in np.nonzero(co)[0]:
                j = ci[np.argmin(np.abs(t[ci]-t[i]))]
                if pr[i] < pr[j]: keep[i] = False
                else: keep[j] = False
        elif mode == "drop_cy":
            cyco = cy & near(t, t[hh], tol); keep[cyco] = False
        t2, p2, pr2 = t[keep], p[keep], pr[keep]
        return post(t2, p2, pr2)
    return f
print("base(pre->resolve)", F(lambda d,t,p,pr: post(t,p,pr)))
for mode in ["drop_hh", "to_cy_lane", "drop_cy"]:
    for tol in [0.02, 0.04]:
        print(mode, tol, F(mk(mode, tol)))
# diagnostics: how many HH are coincident w/ CY and their precision vs ref any-cymbal
n = tp = 0; ncy = 0
for d in D:
    t, p, pr = d["pre"]; rt, rp = d["ref"]
    hh = np.nonzero(p == 3)[0]; cyt = t[(p == 5) | (p == 7)]
    co = hh[near(t[hh], cyt, .03)]; n += len(co)
    tp += near(t[co], rt[rp == 3], .05).sum()
print("HH coincident with CY:", n, "of which matches ref y_cym:", tp)
