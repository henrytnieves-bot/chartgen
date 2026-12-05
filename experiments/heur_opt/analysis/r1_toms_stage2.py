"""Stage 2: stats from stage1 cache: TT detection quality, human lane usage, pitch separability. usage: ... tune"""
import sys, pickle, itertools, collections
import numpy as np
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_toms/"
split = sys.argv[1]
R = pickle.load(open(SC + f"stage1_{split}.pkl", "rb"))
NM = {0:'kick',1:'snare',2:'y_tom',3:'y_cym',4:'b_tom',5:'b_cym',6:'g_tom',7:'g_cym'}
nt = sum(len(r['tt']) for r in R); nm = sum((r['lane'] >= 0).sum() for r in R); nref = sum(len(r['ref_pads']) for r in R)
print(f"TT hits {nt}  matched {nm}  precision {nm/nt:.3f}  ref toms {nref} recall {nm/nref:.3f}  (songs {len(R)})")
c = collections.Counter(); 
for r in R:
    for x in r['near'][r['lane'] < 0]: c[int(x)] += 1
print("unmatched TT hits: ref note within 50ms:", {NM.get(k, 'none'): v for k, v in sorted(c.items())}, " total", sum(c.values()))
mp = np.concatenate([r['miss_peak'] for r in R]); print("missed ref toms: n", len(mp), " TT act at ref time quantiles 10/50/90", np.quantile(mp, [.1, .5, .9]).round(3), " frac >=0.1:", (mp >= .1).mean().round(3), " frac>=.2:", (mp>=.2).mean().round(3))
# strength of matched vs unmatched hits
ms = np.concatenate([r['ts'][r['lane'] >= 0] for r in R]); us = np.concatenate([r['ts'][r['lane'] < 0] for r in R])
print("TT strength matched q25/50/75", np.quantile(ms, [.25, .5, .75]).round(2), " unmatched", np.quantile(us, [.25, .5, .75]).round(2))
for th in [0.32, 0.4, 0.5, 0.6, 0.7]:
    a = (ms >= th).sum(); b = (us >= th).sum(); print(f"  strength>={th}: kept TP {a} FP {b}  prec {a/(a+b):.3f} rec {a/nref:.3f} f1 {2*a/(a+b+nref):.3f}")
# per-song: lanes used by human
lanes = [r['ref_pads'] for r in R]
dist = collections.Counter(len(set(l.tolist())) for l in lanes if len(l) >= 1); print("distinct tom lanes per song (songs with toms):", sorted(dist.items()))
dist2 = collections.Counter(len(set(l.tolist())) for l in lanes if len(l) >= 20); print("  songs with >=20 toms:", sorted(dist2.items()))
tot = collections.Counter(); [tot.update(l.tolist()) for l in lanes]; print("global tom lane share", {NM[k]: round(v / nref, 3) for k, v in tot.items()})
# when only 1 lane used which; when 2
one = collections.Counter(); two = collections.Counter()
for l in lanes:
    s = tuple(sorted(set(l.tolist())))
    if len(l) >= 6:
        if len(s) == 1: one[NM[s[0]]] += 1
        if len(s) == 2: two[tuple(NM[x] for x in s)] += 1
print("1-lane songs:", dict(one)); print("2-lane songs:", dict(two))
# fills: ref toms clustered (gap<0.35 s) -> distinct lanes per fill, direction
fills = []; 
for r in R:
    t, p = r['ref_t'], r['ref_pads']; cur = []
    for i in range(len(t)):
        if cur and t[i] - t[i-1] > 0.35: fills.append(cur); cur = []
        cur.append(p[i])
    if cur: fills.append(cur)
big = [f for f in fills if len(f) >= 3]
print("fills (gap<=.35s) total", len(fills), " with >=3 toms:", len(big), " distinct lanes dist:", sorted(collections.Counter(len(set(f)) for f in big).items()))
tr = collections.Counter()
for f in fills:
    for a, b in zip(f[:-1], f[1:]): tr[(NM[a], NM[b])] += 1
tn = sum(tr.values()); print("tom->tom transitions within fill: stay", sum(v for (a, b), v in tr.items() if a == b) / tn)
print("  y->b", tr[('y_tom','b_tom')], "b->g", tr[('b_tom','g_tom')], "g->b", tr[('g_tom','b_tom')], "b->y", tr[('b_tom','y_tom')], "y->g", tr[('y_tom','g_tom')], "g->y", tr[('g_tom','y_tom')])
# ---------------------------------------------------------------- pitch separability
def acc_tercile(p, y, pads=(2, 4, 6)):
    lo, hi = np.quantile(p, [1/3, 2/3]); pred = np.where(p > hi, 2, np.where(p < lo, 6, 4)); return (pred == y).mean()
def best_split(p, y):
    """best monotone (high->y, mid->b, low->g) 2-threshold split accuracy, oracle in-song"""
    o = np.argsort(-p); ys = y[o]; n = len(y); best = 0
    cy = np.cumsum(ys == 2); cb = np.cumsum(ys == 4); cg = np.cumsum(ys == 6)
    # first i -> y, next j-i -> b, rest g
    I = np.arange(n + 1)
    Y = np.concatenate([[0], cy]); B = np.concatenate([[0], cb]); G = np.concatenate([[0], cg])
    tg = G[-1]
    # acc(i,j)= Y[i] + B[j]-B[i] + tg-G[j]
    best = 0
    for i in range(0, n + 1):
        j = np.arange(i, n + 1); a = Y[i] + B[j] - B[i] + tg - G[j]; best = max(best, a.max())
    return best / n
names = ["v1", "w150", "cent", "skip", "acf", "fb_arg", "fb_cent", "bright"]
print("\n--- pitch estimators on matched TT hits (songs with >=12 matched hits, >=2 lanes used)")
sel = [r for r in R if (r['lane'] >= 0).sum() >= 12 and len(set(r['lane'][r['lane'] >= 0].tolist())) >= 2]
print("songs", len(sel))
wsum = sum((r['lane'] >= 0).sum() for r in sel)
for k in names:
    at = ab = ao = 0; allp = []; ally = []
    for r in sel:
        mk = r['lane'] >= 0; y = r['lane'][mk]; p = r['pit'][k][mk]
        if k in ('bright',): pass
        w = len(y)
        at += acc_tercile(p, y) * w; ab += best_split(p, y) * w
        # reversed order (does the high/low convention hold?)
        ao += best_split(-p, y) * w
    print(f"{k:8s} tercile acc {at/wsum:.3f}   oracle-threshold in-song acc {ab/wsum:.3f}   reversed-order oracle {ao/wsum:.3f}")
# majority baseline and prior-based
mj = sum(max(np.bincount(r['lane'][r['lane']>=0]//2)) for r in sel) / wsum
print("majority-lane-per-song acc (oracle)", round(mj, 3))
# global-threshold across songs for v1 pitch: pooled
for k in ["v1", "w150", "acf", "fb_cent"]:
    P = np.concatenate([r['pit'][k][r['lane'] >= 0] for r in sel]); Y = np.concatenate([r['lane'][r['lane'] >= 0] for r in sel])
    print(k, "pooled median pitch by lane:", {NM[l]: round(float(np.median(P[Y == l])), 1) for l in (2, 4, 6)}, " pooled oracle-threshold acc", round(best_split(P, Y), 3))
# per-song lane mean-pitch ordering consistent?
for k in ["v1", "w150", "acf"]:
    ok = tot_ = 0
    for r in sel:
        mk = r['lane'] >= 0; y = r['lane'][mk]; p = r['pit'][k][mk]
        m = {l: np.median(p[y == l]) for l in set(y.tolist())}
        ls = sorted(m); 
        for a, b in zip(ls[:-1], ls[1:]):  # a<b means a is higher pad (y=2) ; expect m[a] > m[b]
            tot_ += 1; ok += m[a] > m[b]
    print(k, "adjacent-lane median pitch ordered y>b>g:", round(ok / tot_, 3), tot_)
# pad of mismatch confusion for v1 tercile
M = np.zeros((3, 3), int); idx = {2: 0, 4: 1, 6: 2}
for r in sel:
    mk = r['lane'] >= 0; y = r['lane'][mk]; p = r['pit']['v1'][mk]; lo, hi = np.quantile(p, [1/3, 2/3]); pr = np.where(p > hi, 2, np.where(p < lo, 6, 4))
    for a, b in zip(y, pr): M[idx[a], idx[b]] += 1
print("v1 tercile confusion rows=true y,b,g cols=pred y,b,g\n", M)
# fraction of songs / hits that v1 treats as 'all blue' (<6 hits or ptp<=15)
small = sum(1 for r in R if len(r['tt']) < 6); print("songs with <6 TT hits:", small, "of", len(R))
