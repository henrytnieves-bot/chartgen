import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt/analysis")
from r1_cymbals_feats import COLS, OUT
X = np.load(OUT + f"hits_{sys.argv[1]}.npy"); C = {c: X[:, i] for i, c in enumerate(COLS)}
lane, src, bl, song, t = C["ref_lane"], C["src"], C["base_lane"], C["song"], C["t"]
m = (src == 1) & ((lane == 5) | (lane == 7))
print("CY-src b/g hits", m.sum(), "base acc", (bl[m] == lane[m]).mean().round(3), "always-b acc", (lane[m] == 5).mean().round(3))
# song majority oracle
acc = 0
for s in np.unique(song):
    mm = m & (song == s); 
    if mm.sum(): acc += max((lane[mm] == 5).sum(), (lane[mm] == 7).sum())
print("song-majority oracle acc", round(acc / m.sum(), 3))
# per-song purity distribution
pur = []
for s in np.unique(song):
    mm = m & (song == s)
    if mm.sum() >= 10: pur.append(max((lane[mm] == 5).mean(), (lane[mm] == 7).mean()))
pur = np.array(pur); print("songs with >=10 b/g CY hits", len(pur), "purity>0.9:", (pur > .9).mean().round(2), "purity>0.75:", (pur > .75).mean().round(2))
# window majority oracle (+-3 s, excluding self)
for w in (1, 2, 4, 8):
    ok = 0
    for s in np.unique(song):
        idx = np.nonzero(m & (song == s))[0]
        for i in idx:
            nb = idx[(np.abs(t[idx] - t[i]) <= w) & (idx != i)]
            if len(nb) == 0: pred = 5
            else: pred = 5 if (lane[nb] == 5).sum() >= (lane[nb] == 7).sum() else 7
            ok += pred == lane[i]
    print(f"local +-{w}s neighbour-label majority (oracle labels of neighbours) acc", round(ok / m.sum(), 3))
# unsupervised: stronger-than-local-median rule  (crash = louder than local ride)
rel = np.zeros(len(X))
for s in np.unique(song):
    idx = np.nonzero((src == 1) & (song == s))[0]
    for i in idx:
        nb = idx[(np.abs(t[idx] - t[i]) <= 2) & (idx != i)]
        rel[i] = C["aCY"][i] / (np.median(C["aCY"][nb]) + 1e-3) if len(nb) else 1.0
from scipy.stats import rankdata
def auc(x, y):
    r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
print("AUC ride(b) vs crash(g): rel aCY", round(auc(rel[m], lane[m] == 5), 3))
# HH-src hits that ref says b/g : what do they look like (n_cy1)
mh = (src == 0)
for l in (3, 5, 7, -1):
    mm = mh & (lane == l); print("HH-src ref", l, "n", mm.sum(), "median aHH %.2f aCY %.2f n_cy1 %.1f n_hh1 %.1f" % tuple(np.median(C[k][mm]) for k in ("aHH", "aCY", "n_cy1", "n_hh1")))
mc = (src == 1)
for l in (3, 5, 7, -1):
    mm = mc & (lane == l); print("CY-src ref", l, "n", mm.sum(), "median aHH %.2f aCY %.2f n_cy1 %.1f n_hh1 %.1f" % tuple(np.median(C[k][mm]) for k in ("aHH", "aCY", "n_cy1", "n_hh1")))
