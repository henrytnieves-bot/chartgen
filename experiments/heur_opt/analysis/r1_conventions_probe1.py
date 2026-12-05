"""Oracle headroom + confusion + post() effect on cached tune events."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
import kit
from kit import Events
from chartgen.events import resolve_conflicts, micro_f1, class_counts
from chartgen.labels import CLASS_NAMES
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
N = CLASS_NAMES
def ev(x, probs=True):
    return Events(x[0], x[1].astype(np.int8), x[2] if probs else None)
def f1_of(M):  # from confusion: tp = diag, est = col sums, ref = row sums
    tp = np.trace(M[:8,:8]); ne = M[:, :8].sum(); nr = M[:8, :].sum()
    return 2*tp/(ne+nr)
def tot(key):
    M = 0
    for d in D:
        M = M + kit.confusion(ev(d[key]), Events(d["ref"][0], d["ref"][1].astype(np.int8)))
    return M
for key in ["post", "pre"]:
    M = tot(key); print(key, "F1", round(f1_of(M), 4), "n_est", M[:, :8].sum(), "n_ref", M[:8].sum())
    if key == "post": Mp = M
np.set_printoptions(linewidth=200)
print("confusion post rows=ref cols=est", N + ["none"]); print(Mp)
nr = Mp[:8].sum(1); ne = Mp[:, :8].sum(0)
print("ref counts", dict(zip(N, nr))); print("est counts", dict(zip(N, ne)))
base = f1_of(Mp); tp = np.trace(Mp[:8,:8]); NE = Mp[:, :8].sum(); NR = Mp[:8].sum()
print("base", base)
# oracle: every wrong-pad-right-time cell fixed
off = Mp[:8,:8] - np.diag(np.diag(Mp[:8,:8]))
print("oracle fix ALL relabels:", 2*(tp+off.sum())/(NE+NR))
print("top off-diagonal cells (ref->est): count, delta F1 if fixed")
cells = sorted([(off[i,j], i, j) for i in range(8) for j in range(8) if i!=j], reverse=True)[:14]
for c, i, j in cells: print(f"  {N[i]:>6}->{N[j]:<6} {c:7d}  dF1 {2*(tp+c)/(NE+NR)-base:+.4f}")
# one_tom-merged oracle
tm = [2,4,6]
# oracle drop extras (all)
ex = Mp[8,:8].sum(); mi = Mp[:8,8].sum()
print("extras", ex, "misses", mi)
print("oracle drop all extras:", 2*tp/(tp+off.sum()+mi+ (tp+off.sum()) ) if False else 2*tp/((NE-ex)+NR))
print("oracle add all misses:", 2*(tp+mi)/(NE+NR+0))
print("per-class extras/misses/F1 oracle drop extras only in class:")
for c in range(8):
    print(f"  {N[c]:>6} extras {Mp[8,c]:6d} (dF1 if dropped {2*tp/(NE-Mp[8,c]+NR)-base:+.4f})  misses {Mp[c,8]:6d} (dF1 if found {2*(tp+Mp[c,8])/(NE+Mp[c,8]+NR)-base:+.4f})")
# resolve on/off at various settings
def F(fn):
    cc = 0
    for d in D:
        e = fn(d); cc = cc + class_counts(e, Events(d["ref"][0], d["ref"][1].astype(np.int8)))
    return micro_f1(cc)
print("resolve window .025 (v1):", F(lambda d: ev(d["post"], False)))
print("no resolve at all:", F(lambda d: ev(d["pre"], False)))
# only lane clash (no hand limit) / only hand limit
from chartgen.events import _clusters
from chartgen.labels import PAD_LANE, Pad
def lane_only(d, hands=False, lane=True, w=0.025):
    e = ev(d["pre"]); keep = np.ones(len(e), bool)
    for idx in _clusters(e.times, w):
        seen = {}
        if lane:
            for i in sorted(idx, key=lambda i: -e.probs[i]):
                l = PAD_LANE[Pad(e.pads[i])]
                if l in seen: keep[i] = False
                else: seen[l] = i
        if hands:
            h = [i for i in idx if keep[i] and e.pads[i] != 0]
            for i in sorted(h, key=lambda i: -e.probs[i])[2:]: keep[i] = False
    return Events(e.times[keep], e.pads[keep])
print("lane clash only:", F(lambda d: lane_only(d)))
print("hands<=2 only:", F(lambda d: lane_only(d, hands=True, lane=False)))
for w in [0.0, 0.01, 0.04, 0.06]:
    print("both, window", w, F(lambda d: lane_only(d, True, True, w)))
# how many events does resolve drop, and of those how many were correct (tp)?
dr = 0; drtp = 0
for d in D:
    pre, post = ev(d["pre"]), ev(d["post"]); r = Events(d["ref"][0], d["ref"][1].astype(np.int8))
    dr += len(pre) - len(post)
    drtp += class_counts(pre, r)[:,0].sum() - class_counts(post, r)[:,0].sum()
print("resolve dropped", dr, "of which would-have-matched (net tp lost)", drtp)
