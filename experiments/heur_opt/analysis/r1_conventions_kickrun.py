"""Kick 16th-run structure: precision by run length / position parity; then prototype beat-aware thinning."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
from kit import Events
from chartgen.events import class_counts, micro_f1, prf
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def match(et, rt, tol=0.05):
    m = np.zeros(len(et), bool); i = j = 0
    while i < len(et) and j < len(rt):
        d = et[i]-rt[j]
        if abs(d) <= tol: m[i] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return m
def runs(kt, per, thr):
    """list of (start,end) index runs where consecutive IOI < thr*per"""
    g = np.diff(kt) < thr * per; out = []; i = 0; n = len(kt)
    while i < n:
        j = i
        while j < n-1 and g[j]: j += 1
        out.append((i, j)); i = j+1
    return out
stat = {}
for d in D:
    b = d["beats"]
    if len(b) < 8: continue
    per = np.median(np.diff(b)); rt, rp = d["ref"]; rk = np.sort(rt[rp==0])
    t, p, pr = d["post"]; kt = t[p==0]
    if len(kt) < 2: continue
    m = match(kt, rk)
    for i, j in runs(kt, per, 0.33):
        L = j-i+1
        for q in range(L):
            key = (min(L, 9), q % 2)
            s = stat.setdefault(key, [0, 0]); s[0] += 1; s[1] += m[i+q]
print("run length (IOI<0.33 beat), position parity: n, precision")
for L in range(1, 10):
    print(L, *[f"par{par}: n={stat.get((L,par),[0,0])[0]} p={stat.get((L,par),[0,1])[1]/max(stat.get((L,par),[1,0])[0],1):.3f}" for par in (0, 1)])

def F(fn):
    cc = 0
    for d in D:
        t, p, pr = d["post"]; t2, p2 = fn(d, t, p, pr)
        cc = cc + class_counts(Events(t2, p2.astype(np.int8)), Events(d["ref"][0], d["ref"][1].astype(np.int8)))
    return round(micro_f1(cc), 4), round(prf(*cc[0])[2], 4)
def rule(thr, minL, per_fn=None):
    def f(d, t, p, pr):
        b = d["beats"]
        if len(b) < 8: return t, p
        per = per_fn(d) if per_fn else np.median(np.diff(b))
        ki = np.nonzero(p == 0)[0]
        if len(ki) < 2: return t, p
        kt = t[ki]; keep = np.ones(len(t), bool)
        for i, j in runs(kt, per, thr):
            if j-i+1 >= minL: keep[ki[i+1:j+1:2]] = False
        return t[keep], p[keep]
    return f
print("base", F(lambda d,t,p,pr: (t,p)))
for thr in [0.28, 0.33, 0.4, 0.55]:
    for minL in [3, 4, 5]:
        print("oracle-beat thr", thr, "minL", minL, F(rule(thr, minL)))
print("--- seconds-only (no tempo), per=1")
for thr in [0.10, 0.12, 0.14, 0.16, 0.18]:
    print("thr_s", thr, "minL3", F(rule(thr, 3, per_fn=lambda d: 1.0)))
# tempo from hi-level: per estimated as median ref-free: snare/kick IOI mode proxy -> use median of beats * (1+/-) error test
for err in [0.9, 1.1, 1.25]:
    print("beat period error x", err, F(rule(0.4, 3, per_fn=lambda d, e=err: e*np.median(np.diff(d["beats"])))))
print("--- gating by true kick2x presence (oracle) with seconds rule")
def gated(thr, minL, gate):
    r = rule(thr, minL, per_fn=lambda d: 1.0)
    def f(d, t, p, pr):
        return r(d, t, p, pr) if gate(d) else (t, p)
    return f
for thr in [0.14, 0.16, 0.18]:
    print(thr, "gate has_kick2x", F(gated(thr, 3, lambda d: len(d["kick2x"]) > 0)), " minL2:", F(gated(thr, 2, lambda d: len(d["kick2x"]) > 0)))
for thr in [0.12, 0.13, 0.15]:
    print("ungated minL3 thr", thr, F(rule(thr, 3, per_fn=lambda d: 1.0)), "minL4", F(rule(thr, 4, per_fn=lambda d: 1.0)))
