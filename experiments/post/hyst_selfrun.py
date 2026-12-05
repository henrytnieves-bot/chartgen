"""Does a self-supported run (>= n evenly spaced g peaks with p >= lo, charted or not) separate real crashes on hat/snare hits?"""
import sys, pickle
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
from crash_data import load
import streams_lib as L
from chartgen.events import candidates
from chartgen.tempo import Grid
from hyst_table import near, TH
def chain_len(t, lo_gap=0.4, hi_gap=4.0, tol_abs=0.06, tol_rel=0.03):
    """for each peak time: longest run of consecutive peaks (in this list) with equal gaps that contains it."""
    n = len(t); out = np.ones(n, int)
    if n < 2: return out
    g = np.diff(t); i = 0
    while i < n - 1:
        if not (lo_gap <= g[i] <= hi_gap): i += 1; continue
        j = i
        while j + 1 < n - 1 and lo_gap <= g[j + 1] <= hi_gap and abs(g[j + 1] - g[i]) <= tol_abs + tol_rel * g[i]: j += 1
        out[i:j + 2] = np.maximum(out[i:j + 2], j - i + 2); i = j + 1
    return out
for split in ("tune_small", "holdout_small"):
    rows = []
    for sg in load(split):
        P = sg["probs"].astype(np.float32); grid = Grid(sg["knots"], [], []); notes = L.model_notes(P, TH, grid)
        nt = lambda pads: np.sort(np.array([n.time for n in notes if int(n.pad) in pads], float))
        C, Ty, Ts = nt((7,)), nt((3,)), nt((1,))
        cand = candidates(P, floor=0.15)[:, 7]; fr = np.flatnonzero(cand & (P[:, 7] >= 0.35)); t = fr / 100.0; p = P[fr, 7]
        ht, hp = sg["htimes"], sg["hpads"]; hg = np.sort(ht[hp == 7]); hy = np.sort(ht[hp == 3])
        cl = chain_len(t); chg = near(t, C, 0.03)
        for k in range(len(t)):
            rows.append((cl[k], chg[k], near(t[k:k+1], Ty, 0.06)[0], near(t[k:k+1], Ts, 0.06)[0], near(t[k:k+1], hg, 0.05)[0], near(t[k:k+1], hy, 0.05)[0], p[k]))
    R = np.array(rows, float)
    print("==", split, "peaks p>=0.35:", len(R))
    for sel, nm in ((R[:, 1] == 0, "uncharted (sub-thr or dropped)"), ((R[:, 1] == 0) & (R[:, 2] == 1), "uncharted, hat charted"), ((R[:, 1] == 0) & (R[:, 2] == 1) & (R[:, 3] == 1), "uncharted, hat+snare charted")):
        for n in (1, 2, 3, 4, 5, 6):
            m = sel & (R[:, 0] >= n); k = int(m.sum())
            print(f"  {nm:34s} chain>={n}: n={k:5d} human green {R[m,4].mean() if k else 0:.3f} human hat {R[m,5].mean() if k else 0:.3f}")
