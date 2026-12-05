"""Charter consistency: how much of per-song convention variance (ride share, hat-only-y share, kick2x use, tom lanes) is between charters."""
import sys, pickle, numpy as np, collections
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
rows = []
for d in D:
    c = np.bincount(d["ref"][1], minlength=8).astype(float); n = c.sum()
    if n < 100 or not d["charter"]: continue
    rows.append((d["charter"], c[5]/max(c[5]+c[7], 1), c[5]/max(c[3]+c[5]+c[7], 1), len(d["kick2x"]) > 0, c[0]/n, (c[2]+c[4]+c[6])/n, c[1]/n, d["secs"]))
cnt = collections.Counter(r[0] for r in rows)
big = {k for k, v in cnt.items() if v >= 5}
print("songs", len(rows), "charters", len(cnt), "charters>=5 songs", len(big), "songs in them", sum(cnt[k] for k in big))
def eta2(idx, name):
    sel = [r for r in rows if r[0] in big]; y = np.array([r[idx] for r in sel], float); g = collections.defaultdict(list)
    for r, v in zip(sel, y): g[r[0]].append(v)
    ss_b = sum(len(v)*(np.mean(v)-y.mean())**2 for v in g.values()); ss_t = ((y-y.mean())**2).sum()
    # adjusted for small groups
    k = len(g); n = len(y); adj = 1 - (1-ss_b/ss_t)*(n-1)/(n-k)
    print(f"{name:28s} mean {y.mean():.3f} sd {y.std():.3f} eta2 {ss_b/ss_t:.3f} adj {adj:.3f}")
eta2(1, "ride share b/(b+g)"); eta2(2, "b share of cymbals"); eta2(3, "has kick2x"); eta2(4, "kick fraction"); eta2(5, "tom fraction"); eta2(6, "snare fraction")
