"""Ref kick IOI (in beats) vs kick2x; and est kick IOI in beats split by tp/extra."""
import sys, pickle, numpy as np
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
bins = [0, .15, .2, .3, .4, .55, .75, 1.1, 2, 100]
H_ref = np.zeros(len(bins)-1); H_k2 = np.zeros(len(bins)-1)
H_ok = np.zeros(len(bins)-1); H_ex = np.zeros(len(bins)-1)
def match(et, rt, tol=0.05):
    m = np.zeros(len(et), bool); i = j = 0
    while i < len(et) and j < len(rt):
        d = et[i]-rt[j]
        if abs(d) <= tol: m[i] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return m
for d in D:
    b = d["beats"]
    if len(b) < 8: continue
    per = np.median(np.diff(b))
    rt, rp = d["ref"]; rk = np.sort(rt[rp == 0])
    if len(rk) > 1: H_ref += np.histogram(np.minimum(np.diff(rk)[:], 1e3) / per, bins)[0]
    t, p, pr = d["post"]; kt = t[p == 0]
    if len(kt) < 2: continue
    m = match(kt, rk)
    ioi_prev = np.r_[99, np.diff(kt)] / per
    H_ok += np.histogram(ioi_prev[m], bins)[0]; H_ex += np.histogram(ioi_prev[~m], bins)[0]
print("bins (IOI/beat):", bins)
print("ref kick IOI hist ", H_ref.astype(int))
print("est kick (tp) IOI ", H_ok.astype(int))
print("est kick (extra)  ", H_ex.astype(int))
print("precision per bin ", np.round(H_ok / np.maximum(H_ok + H_ex, 1), 3))
