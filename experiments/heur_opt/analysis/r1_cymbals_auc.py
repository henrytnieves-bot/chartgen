import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt/analysis")
from r1_cymbals_feats import COLS, OUT
split = sys.argv[1]
X = np.load(OUT + f"hits_{split}.npy"); C = {c: X[:, i] for i, c in enumerate(COLS)}
def auc(x, y):  # P(x[y]>x[~y])
    from scipy.stats import rankdata
    r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
lane, src, bl = C["ref_lane"], C["src"], C["base_lane"]
print("hits", len(X), "FP (no ref cym within 50ms)", (lane < 0).mean().round(3))
for sname, sv in (("HH-src", 0), ("CY-src", 1)):
    m = src == sv
    print(sname, "n", m.sum(), "FP%", (lane[m] < 0).mean().round(3), "ref lane dist y/b/g", [round(float((lane[m] == l).mean()), 3) for l in (3, 5, 7)])
    print("  base-lane vs ref-lane (rows base 3/5/7; cols ref 3/5/7/none)")
    for b in (3, 5, 7):
        mm = m & (bl == b)
        print("  ", b, [int((mm & (lane == l)).sum()) for l in (3, 5, 7, -1)])
feats = ["aHH", "aCY", "cen", "hi_frac", "decay", "jump", "n_cy1", "n_hh1", "n_cy4", "n_hh4", "gap_prev_cy", "gap_prev_any", "ioi_reg", "kick_near", "snare_near", "flux"]
def table(title, m, pos, neg):
    mm = m & ((lane == pos) | (lane == neg))
    y = lane[mm] == pos
    print(title, "n", mm.sum(), "pos frac", y.mean().round(3))
    print("   ", "  ".join(f"{f}:{auc(C[f][mm], y):.2f}" for f in feats))
table("CY-src: ride(b) vs crash(g)", src == 1, 5, 7)
table("CY-src: ride(b) vs hat(y)", src == 1, 5, 3)
table("CY-src: crash(g) vs hat(y)", src == 1, 7, 3)
table("HH-src: hat(y) vs ride(b)", src == 0, 3, 5)
table("HH-src: hat(y) vs crash(g)", src == 0, 3, 7)
table("ALL: ref cym vs FP", src >= 0, 99, -1) if False else None
for sname, sv in (("HH-src", 0), ("CY-src", 1)):
    m = (src == sv); y = lane[m] >= 0
    print(sname, "TP vs FP AUC", "  ".join(f"{f}:{auc(C[f][m], y):.2f}" for f in feats))
