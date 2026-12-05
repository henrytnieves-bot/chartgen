"""Stage 3: lane-assignment rules by pitch quantile cuts / 2-means, accuracy on matched TT hits (tune cache)."""
import sys, pickle, numpy as np
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_toms/"
R = pickle.load(open(SC + f"stage1_{sys.argv[1]}.pkl", "rb"))
sel = [r for r in R if (r['lane'] >= 0).sum() >= 6]
W = sum((r['lane'] >= 0).sum() for r in sel)
def run(k, q1, q2, f=lambda p: p):
    a = 0
    for r in sel:
        mk = r['lane'] >= 0; y = r['lane'][mk]; p = f(r['pit'][k][r['pit'][k] > 0] if False else r['pit'][k])  # all hits define quantiles
        lo, hi = np.quantile(p, [q1, q2]); pr = np.where(p > hi, 2, np.where(p < lo, 6, 4))
        a += (pr[mk] == y).sum()
    return a / W
for k in ["v1", "w150", "skip"]:
    print(k)
    for q1, q2 in [(1/3, 2/3), (.4, .6), (.45, .55), (.5, .5), (.4, .5), (.35, .55), (.3, .6), (.4, .65)]:
        print(f"   cuts {q1:.2f}/{q2:.2f} acc {run(k, q1, q2):.3f}")
# 2-means on log pitch, with b assigned if middle gap... just 2 lanes y/g
def two_means(p):
    x = np.log(np.maximum(p, 1)); c = np.array([np.quantile(x, .25), np.quantile(x, .75)])
    for _ in range(20):
        a = np.abs(x[:, None] - c[None]).argmin(1)
        if (a == 0).all() or (a == 1).all(): break
        c = np.array([x[a == 0].mean(), x[a == 1].mean()])
    return x, c
for k in ["v1", "w150"]:
    a = 0
    for r in sel:
        mk = r['lane'] >= 0; y = r['lane'][mk]; x, c = two_means(r['pit'][k]); 
        pr = np.where(np.abs(x - c[1]) < np.abs(x - c[0]), 2, 6)
        a += (pr[mk] == y).sum()
    print(k, "2-means y/g only acc", round(a / W, 3))
    # 3-lane: 2 means, plus b = within +-d of midpoint
    for d in [0.05, 0.1, 0.15, 0.25]:
        a = 0
        for r in sel:
            mk = r['lane'] >= 0; y = r['lane'][mk]; x, c = two_means(r['pit'][k]); mid = c.mean()
            pr = np.where(np.abs(x - mid) < d * (c[1] - c[0]) * 2, 4, np.where(x > mid, 2, 6)); a += (pr[mk] == y).sum()
        print(f"   2-means + blue band d={d} acc {a / W:.3f}")
