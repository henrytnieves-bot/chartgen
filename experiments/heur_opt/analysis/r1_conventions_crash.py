"""For CY-sourced est events matched to ref b_cym/g_cym: P(crash=g) vs structural features."""
import sys, pickle, numpy as np
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
rows = []
for d in D:
    t, p, pr = d["pre"]; rt, rp = d["ref"]; b = d["beats"]
    cy = np.nonzero((p == 5) | (p == 7))[0]
    if len(cy) == 0 or len(b) < 8: continue
    ct = t[cy]
    kt = t[p == 0]; st = t[p == 1]; ht = t[p == 3]
    per = np.median(np.diff(b))
    # downbeats approx: use chart beats every 4th; phase unknown -> use nearest-beat distance
    for n, i in enumerate(cy):
        near = np.abs(rt - t[i]) <= .05
        if not near.any(): continue
        labs = rp[near]
        if 7 in labs: y = 1
        elif 5 in labs: y = 0
        else: continue
        x = t[i]
        nb = np.argmin(np.abs(b - x)); beatdist = abs(b[nb] - x) / per
        # prior/next cymbal gaps
        gprev = x - ct[n-1] if n > 0 else 9; gnext = ct[n+1] - x if n+1 < len(ct) else 9
        hasK = np.any(np.abs(kt - x) <= .03); hasS = np.any(np.abs(st - x) <= .03)
        hh_near = np.sum(np.abs(ht - x) <= .1)
        ncy_win = np.sum(np.abs(ct - x) <= 1.0)
        rows.append((y, pr[i], gprev/per, gnext/per, hasK, hasS, hh_near, ncy_win, beatdist, nb % 4 == 0, p[i] == 7, ncy_win))
A = np.array(rows, float); y = A[:, 0]
print("n", len(A), "P(g)", y.mean())
def tab(name, col, bins):
    print(name)
    for lo, hi in zip(bins[:-1], bins[1:]):
        s = (col >= lo) & (col < hi)
        if s.sum() > 200: print(f"  [{lo:.2f},{hi:.2f}) n={int(s.sum()):7d}  P(g)={y[s].mean():.3f}")
tab("strength", A[:, 1], [0, .3, .4, .5, .6, .7, .8, .9, 1.1])
tab("gap to previous CY (beats)", A[:, 2], [0, .3, .6, 1.1, 2.1, 4, 8, 100])
tab("gap to next CY (beats)", A[:, 3], [0, .3, .6, 1.1, 2.1, 4, 8, 100])
tab("simultaneous kick", A[:, 4], [0, .5, 1.5])
tab("simultaneous snare", A[:, 5], [0, .5, 1.5])
tab("HH hits within 100ms", A[:, 6], [0, 1, 2, 3, 100])
tab("CY count within 1 s", A[:, 7], [0, 2, 3, 5, 8, 12, 100])
tab("beat distance (beat frac)", A[:, 8], [0, .05, .1, .25, .5])
tab("on beat-4k (every 4th beat, phase arbitrary)", A[:, 9], [0, .5, 1.5])
print("current rule accuracy (pad 7 <-> g):", ((A[:, 10] == 1) == (y == 1)).mean())
