"""Cache tom pitch for est TT hits (tune), then test quantile-cut variants."""
import sys, pickle, os, numpy as np
sys.path.insert(0, "experiments/heur_opt")
import kit, base
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
S = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tompitch.pkl"
if not os.path.exists(S):
    out = []
    with kit.cpu_slots(1):
        for s in kit.songs("tune"):
            v = s.blind(); h = base.detect(v)
            t = h[kit.TT][0]
            out.append((s.md5, t, h[kit.TT][1], np.array([kit.tom_pitch(v.audio4k, x) for x in t])))
            s.free()
    pickle.dump(out, open(S, "wb"))
TP = pickle.load(open(S, "rb"))
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
assert all(a[0] == b["md5"] for a, b in zip(TP, D))
def F(assign):
    cc = 0; oc = 0
    for (md5, tt, ts, pit), d in zip(TP, D):
        t, p, pr = d["post"]; keep = ~np.isin(p, (2, 4, 6))
        # toms removed by resolve in v1 are ignored: reinsert all est TT then drop none (small effect); use pre-resolve consistent approach
        pad = assign(pit) if len(tt) else np.zeros(0, int)
        # keep only toms that survived v1 resolve (time match)
        surv = np.zeros(len(tt), bool)
        tom_t = t[np.isin(p, (2, 4, 6))]
        if len(tt): 
            i = np.searchsorted(tom_t, tt - 1e-6); surv = (i < len(tom_t)) & (np.abs(tom_t[np.clip(i, 0, max(len(tom_t)-1,0))] - tt) < 1e-6) if len(tom_t) else surv
        T = np.r_[t[keep], tt[surv]]; Pd = np.r_[p[keep], pad[surv]] if len(tt) else p[keep]
        o = np.argsort(T, kind="stable")
        e = Events(T[o], Pd[o].astype(np.int8)); r = Events(d["ref"][0], d["ref"][1].astype(np.int8))
        cc = cc + class_counts(e, r); oc = oc + class_counts(kit.one_tom(e), kit.one_tom(r))
    return round(micro_f1(cc), 4), round(micro_f1(oc), 4), [round(prf(*cc[c])[2], 3) for c in (2, 4, 6)]
def cuts(qa, qb, minhits=6, rng=15.0):
    def f(pit):
        if len(pit) >= minhits and np.ptp(pit) > rng: lo, hi = np.quantile(pit, [qa, qb])
        else: lo = hi = np.median(pit)
        return np.where(pit > hi, 2, np.where(pit < lo, 6, 4))
    return f
print("v1 terciles", F(cuts(1/3, 2/3)))
for qa, qb in [(.4, .6), (.45, .55), (.3, .6), (.4, .7), (.5, .5), (.3, .5), (.5, .7), (.25, .5), (.5, .75)]:
    print("cuts", qa, qb, F(cuts(qa, qb)))
print("--- two-lane clustering")
def kmeans2(pit, it=20):
    c = np.quantile(pit, [.25, .75])
    for _ in range(it):
        a = np.abs(pit[:, None]-c[None]).argmin(1)
        for k in (0, 1):
            if (a == k).any(): c[k] = np.median(pit[a == k])
    return c
def km(split3_ratio=None, minhits=6):
    def f(pit):
        if len(pit) < minhits or np.ptp(pit) < 15: return np.full(len(pit), 4)
        lp = np.log(np.maximum(pit, 1)); c = kmeans2(lp); mid = c.mean()
        pad = np.where(lp > mid, 2, 6)
        if split3_ratio is not None and abs(c[1]-c[0]) > split3_ratio:  # wide spread -> add blue in the middle band
            w = abs(c[1]-c[0])/4
            pad = np.where(np.abs(lp-mid) < w, 4, pad)
        return pad
    return f
print("kmeans2 (log pitch)", F(km()))
for r in [0.5, 0.7, 0.9]:
    print("kmeans2 + blue middle band if centre gap >", r, F(km(r)))
