"""Snare misses: coincident with what? periodic gap-fill (x-g, x+g present) precision, and with activation support."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
import kit
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def hit(x, arr, tol):
    if not len(arr): return np.zeros(len(x), bool)
    i = np.searchsorted(arr, x); l = arr[np.clip(i-1, 0, len(arr)-1)]; r = arr[np.clip(i, 0, len(arr)-1)]
    return np.minimum(np.abs(x-l), np.abs(x-r)) <= tol
tot = dict(miss=0, w_hat=0, w_kick=0, w_tom=0, w_anything=0)
for d in D:
    t, p, pr = d["post"]; rt, rp = d["ref"]
    s = np.sort(t[p == 1]); rs = np.sort(rt[rp == 1]); miss = rs[~hit(rs, s, .05)]
    tot["miss"] += len(miss)
    tot["w_hat"] += hit(miss, np.sort(t[p == 3]), .05).sum(); tot["w_kick"] += hit(miss, np.sort(t[p == 0]), .05).sum()
    tot["w_tom"] += hit(miss, np.sort(t[np.isin(p, (2, 4, 6))]), .05).sum()
    tot["w_anything"] += hit(miss, np.sort(t), .05).sum()
print(tot)
# periodic fill
def fill(d, t, p, tol=.03, gmin=.2, gmax=1.3, hatonly=False):
    s = np.sort(t[p == 1]); out = []
    for i in range(len(s)-1):
        g = s[i+1]-s[i]
        if gmin*2 < g < gmax*2:
            x = s[i]+g/2
            # require neighbours consistent
            ok = (i > 0 and abs((s[i]-s[i-1]) - g) < tol*3) or (i+2 < len(s) and abs((s[i+2]-s[i+1]) - g) < tol*3)
            if ok: out.append(x)
    return np.array(out)
n = m = 0
for d in D:
    t, p, pr = d["post"]; rt, rp = d["ref"]
    o = fill(d, t, p)
    if len(o): n += len(o); m += hit(o, np.sort(rt[rp == 1]), .05).sum()
print("snare mid-gap fill candidates", n, "precision", m/max(n,1))
