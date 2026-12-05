import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt/analysis")
from r1_cymbals_feats import COLS, OUT
X = np.load(OUT + "hits_tune_small.npy"); C = {c: X[:, i] for i, c in enumerate(COLS)}
lane, src = C["ref_lane"], C["src"]
m = (src == 1) & ((lane == 5) | (lane == 7)); y = lane[m] == 5
print("n", m.sum(), "base-rule acc", (C["base_lane"][m] == lane[m]).mean().round(3))
best = []
for feat in ("n_cy1", "n_cy4"):
    for a in range(1, 30):
        for hh in (None, 1, 3):
            for gp in (None, 0.25, 0.4, 0.6, 1.0):
                ride = C[feat][m] >= a
                if hh is not None: ride &= C["n_hh1"][m] <= hh
                if gp is not None: ride &= C["gap_prev_cy"][m] <= gp
                best.append(((ride == y).mean(), feat, a, hh, gp))
best.sort(key=lambda r: -r[0]); print(best[:6])
