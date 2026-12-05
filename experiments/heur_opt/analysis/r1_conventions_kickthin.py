"""Kick-run thinning rule prototypes on cached tune post events. Reports micro F1 and kick F1."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def F(fn, ds=D):
    cc = 0
    for d in ds:
        t, p, pr = d["post"]; t2, p2 = fn(d, t, p, pr)
        cc = cc + class_counts(Events(t2, p2.astype(np.int8)), Events(d["ref"][0], d["ref"][1].astype(np.int8)))
    return micro_f1(cc), prf(*cc[0])[2]
def ident(d, t, p, pr): return t, p
def oracle_k2(d, t, p, pr):
    k2 = d["kick2x"]
    if not len(k2): return t, p
    keep = np.ones(len(t), bool)
    for i in np.nonzero(p == 0)[0]:
        if np.min(np.abs(k2 - t[i])) <= 0.05: keep[i] = False
    return t[keep], p[keep]
def thin(T, mode, ratio=None):
    def f(d, t, p, pr):
        ki = np.nonzero(p == 0)[0]
        if len(ki) < 2: return t, p
        kt = t[ki]; ks = pr[ki]
        gap = np.diff(kt) < T
        drop = np.zeros(len(ki), bool)
        i = 0
        n = len(ki)
        while i < n:
            j = i
            while j < n - 1 and gap[j]: j += 1
            L = j - i + 1  # run i..j
            if L >= 2:
                idx = np.arange(i, j + 1)
                if mode == "odd": drop[idx[1::2]] = True
                elif mode == "even": drop[idx[0::2]] = True
                elif mode == "weak":  # in each consecutive pair drop weaker
                    for a in range(i, j, 2):
                        b = a + 1
                        drop[a if ks[a] < ks[b] else b] = True
            i = j + 1
        keep = np.ones(len(t), bool); keep[ki[drop]] = False
        return t[keep], p[keep]
    return f
print("base", F(ident))
print("oracle drop kick2x", F(oracle_k2))
for T in [0.09, 0.11, 0.13, 0.15, 0.17]:
    for mode in ["odd", "even", "weak"]:
        print(T, mode, F(thin(T, mode)))
