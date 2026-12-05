"""Tom conventions: fallback songs, ref lane distribution, per-song number of tom lanes used."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def nearest(x, arr, rp):
    i = np.searchsorted(arr, x); l = np.clip(i-1, 0, len(arr)-1); r = np.clip(i, 0, len(arr)-1)
    dl = np.abs(x-arr[l]); dr = np.abs(x-arr[r]); j = np.where(dl <= dr, l, r)
    return j, np.minimum(dl, dr)
fb_hist = np.zeros(3); nfb = 0; norm_hist = np.zeros((3, 3)); nfb_est_tp = 0
nlanes = []
lanes_hist = np.zeros(4)
tom_ref_counts = []
for d in D:
    t, p, pr = d["post"]; rt, rp = d["ref"]
    et = np.nonzero(np.isin(p, (2, 4, 6)))[0]
    rc = np.bincount(rp, minlength=8)[[2, 4, 6]]
    lanes_hist[(rc > 0.05 * max(rc.sum(), 1)).sum()] += (rc.sum() > 20)
    if len(et) == 0: continue
    ti = np.nonzero(np.isin(rp, (2, 4, 6)))[0]
    if not len(ti): continue
    j, dist = nearest(t[et], rt[ti], rp[ti])
    ok = dist <= .05; rl = {2: 0, 4: 1, 6: 2}
    fb = np.all(p[et] == 4)
    for e, jj, o in zip(et, j, ok):
        if not o: continue
        r = rl[int(rp[ti][jj])]
        if fb: fb_hist[r] += 1
        else: norm_hist[rl[int(p[e])], r] += 1
    nfb += fb
print("fallback songs (all est toms blue):", nfb, "of", len(D))
print("ref lane (y,b,g) of matched toms in fallback songs", fb_hist, fb_hist/fb_hist.sum())
print("non-fallback songs: rows est y,b,g ; cols ref y,b,g\n", norm_hist.astype(int))
print("per-song count of ref tom lanes used (>5% share), among songs with >20 toms [0,1,2,3]:", lanes_hist)
