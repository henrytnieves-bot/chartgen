"""y_cym misses: coincident with est kick/snare? gap-fill candidates (midpoint of a doubled hat gap); precision."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def hit(x, arr, tol): 
    if not len(arr): return np.zeros(len(x), bool)
    i = np.searchsorted(arr, x); l = arr[np.clip(i-1, 0, len(arr)-1)]; r = arr[np.clip(i, 0, len(arr)-1)]
    return np.minimum(np.abs(x-l), np.abs(x-r)) <= tol
tot = dict(miss=0, miss_k=0, miss_s=0, miss_ks=0, miss_hand2=0)
cand = [0, 0]; Fadd = []
def R(d): return Events(d["ref"][0], d["ref"][1].astype(np.int8))
def run(add_fn=None):
    cc = 0
    for d in D:
        t, p, pr = d["post"]
        if add_fn:
            nt = add_fn(d, t, p, pr)
            if len(nt): t = np.r_[t, nt]; p = np.r_[p, np.full(len(nt), 3)]
        cc = cc + class_counts(Events(t, p.astype(np.int8)), R(d))
    return round(micro_f1(cc), 4), round(prf(*cc[3])[2], 3)
for d in D:
    t, p, pr = d["post"]; rt, rp = d["ref"]
    h = np.sort(t[p == 3]); rh = np.sort(rt[rp == 3])
    miss = rh[~hit(rh, h, .05)]
    tot["miss"] += len(miss)
    k = hit(miss, np.sort(t[p == 0]), .03); s = hit(miss, np.sort(t[p == 1]), .03)
    tot["miss_k"] += k.sum(); tot["miss_s"] += s.sum(); tot["miss_ks"] += (k | s).sum()
    # gap fill candidates
    if len(h) > 3:
        g = np.diff(h)
        for i in range(1, len(g)-1):
            loc = np.median(np.r_[g[i-1], g[i+1]])
            if 0.08 < loc < 0.6 and abs(g[i] - 2*loc) < 0.25*loc and abs(g[i-1]-g[i+1]) < 0.25*loc:
                cand[0] += 1; cand[1] += hit(np.array([h[i] + g[i]/2]), rh, .05)[0]
print(tot)
print("gap-fill candidates", cand[0], "precision", cand[1]/max(cand[0],1))
def fill(d, t, p, pr, tol=.25, maxg=.6):
    h = np.sort(t[p == 3]); out = []
    if len(h) > 3:
        g = np.diff(h)
        for i in range(1, len(g)-1):
            loc = np.median(np.r_[g[i-1], g[i+1]])
            if 0.08 < loc < maxg and abs(g[i]-2*loc) < tol*loc and abs(g[i-1]-g[i+1]) < tol*loc:
                out.append(h[i]+g[i]/2)
    return np.array(out)
print("base", run())
for tol in [.15, .25, .35]:
    print("fill tol", tol, run(lambda d,t,p,pr: fill(d,t,p,pr,tol)))

print("---- add hat under kick/snare when hat grid continues")
def grid_add(d, t, p, pr, tolr=0.12, srcs=(0, 1), sided="both", gmax=0.6, pad_hand_ok=True):
    h = np.sort(t[p == 3]); out = []
    if len(h) < 3: return np.array(out)
    for x in t[np.isin(p, srcs)]:
        if hit(np.array([x]), h, .04)[0]: continue
        i = np.searchsorted(h, x)
        if i == 0 or i >= len(h): continue
        a, b = h[i-1], h[i]
        g = b - a
        if not (0.08 < g/2 < gmax): continue
        if abs((x-a) - g/2) > tolr*g/2*2 and abs((x-a)-g/2) > 0.03: continue
        # neighbours consistent: x-a ~ b-x implies midpoint; also require previous gap about g/2
        if sided == "both" and i >= 2 and i+1 < len(h):
            if abs((a - h[i-2]) - g/2) > .3*g/2 and abs((h[i+1]-b) - g/2) > .3*g/2: continue
        out.append(x)
    return np.array(out)
def prec(fn):
    n = m = 0
    for d in D:
        t, p, pr = d["post"]; rt, rp = d["ref"]
        o = fn(d, t, p, pr)
        if len(o): n += len(o); m += hit(o, np.sort(rt[rp == 3]), .05).sum()
    return n, round(m/max(n,1), 3)
for srcs in [(0,), (1,), (0, 1)]:
    for tolr in [.15, .3]:
        f = lambda d,t,p,pr: grid_add(d,t,p,pr,tolr,srcs)
        print("srcs", srcs, "tol", tolr, "n,prec", prec(f), "F1,hatF1", run(f))
