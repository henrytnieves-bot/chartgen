"""Ride (blue) vs crash (green) among CY detections that time-match a ref b_cym/g_cym: do periodicity / downbeat features separate them?"""
import sys, os, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import kit
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
split = sys.argv[1]
R = {r["md5"]: r for r in pickle.load(open(f"{SCR}/dump_{split}_0.5.pkl", "rb"))}
X = []; Y = []; CUR = []; SID = []; si = 0
for s in kit.songs(split):
    r = R[s.md5]; db = np.asarray(s.chart["downbeats"], float)
    m = np.nonzero(np.isin(r["bp"], [5, 7]))[0]; t = r["bt"][m]; cur = r["bp"][m]
    rm = np.nonzero(np.isin(r["rp"], [5, 7]))[0]; rt = r["rt"][rm]; rl = r["rp"][rm]
    if len(t) < 2 or not len(rt): continue
    j = np.clip(np.searchsorted(rt, t), 1, len(rt)-1) if len(rt) > 1 else np.zeros(len(t), int)
    dd = np.abs(rt[j]-t); dd1 = np.abs(rt[np.maximum(j-1, 0)]-t); jj = np.where(dd <= dd1, j, np.maximum(j-1, 0)); ok = np.minimum(dd, dd1) <= 0.05
    prev = np.diff(t, prepend=-9); nxt = np.diff(t, append=99)
    reg = np.where((prev < 3) & (nxt < 3), np.abs(np.log(prev/ np.maximum(nxt, 1e-3))), 3.0)
    dens = np.array([(np.abs(t-x) <= 1.0).sum() for x in t]); dens3 = np.array([(np.abs(t-x) <= 3.0).sum() for x in t])
    hh = r["bt"][r["bp"] == 3]; hdens = np.array([(np.abs(hh-x) <= 1.0).sum() for x in t])
    dbd = np.abs(db[np.clip(np.searchsorted(db, t), 1, len(db)-1)] - t) if len(db) > 1 else np.full(len(t), 9.)
    dbd = np.minimum(dbd, np.abs(db[np.clip(np.searchsorted(db, t), 1, len(db)-1)-1] - t)) if len(db) > 1 else dbd
    for k in np.nonzero(ok)[0]:
        X.append((dens[k], dens3[k], reg[k], min(prev[k], nxt[k]), dbd[k], hdens[k], prev[k], nxt[k])); Y.append(rl[jj[k]] == 5); CUR.append(cur[k] == 5); SID.append(si)
    si += 1; s.free()
SID = np.array(SID); X = np.array(X); Y = np.array(Y); CUR = np.array(CUR)
print("n matched cym-origin notes", len(Y), " ref ride share", Y.mean(), " current rule acc", (CUR == Y).mean())
names = ["dens±1s", "dens±3s", "irregularity", "min IOI", "dist to downbeat", "HH dens±1s", "prev", "nxt"]
def best_thr(f, sign):
    qs = np.quantile(f, np.linspace(0.02, 0.98, 49)); accs = [((f > q) == Y).mean() if sign > 0 else ((f <= q) == Y).mean() for q in qs]
    i = int(np.argmax(accs)); return qs[i], accs[i]
for i, n in enumerate(names):
    a = best_thr(X[:, i], 1); b = best_thr(X[:, i], -1); print(f"  {n:18s} best single-threshold acc: {max(a[1], b[1]):.3f} (thr {a[0] if a[1]>=b[1] else b[0]:.3f}, {'>' if a[1]>=b[1] else '<='} => ride)")
# simple 2-feature combo: ride if dens3 >= a and downbeat dist > b ... grid search
best = (0,)
for a in (2, 3, 4, 6, 8, 12):
    for b in (0.02, 0.05, 0.1, 0.2, 9):
        for c in (0, 1, 2, 4, 99):
            p = (X[:, 1] >= a) & (X[:, 4] > b) & (X[:, 5] <= c)
            acc = (p == Y).mean()
            if acc > best[0]: best = (acc, a, b, c)
print("grid rule (dens3>=a & downbeat dist>b [oracle] & HHdens<=c): acc, a,b,c =", best)
best = (0,)
for a in (2, 3, 4, 6, 8, 12, 16):
    for c in (0, 1, 2, 4, 99):
        for dd in (0.5, 1, 2):
            p = (X[:, 0 if dd == .5 else 1] >= a) & (X[:, 5] <= c)
            acc = (p == Y).mean()
            if acc > best[0]: best = (acc, a, c, dd)
print("audio-only (dens>=a & HHdens<=c): acc, a,c,win =", best)

# per-song oracle: constant colour per song (majority)
acc = 0
for i in np.unique(SID):
    m = SID == i; acc += max(Y[m].sum(), (~Y[m]).sum())
print("oracle one-colour-per-song accuracy:", acc/len(Y))
# oracle: per-song best of {current rule, all ride, all crash}
acc = 0
for i in np.unique(SID):
    m = SID == i; acc += max((CUR[m] == Y[m]).sum(), Y[m].sum(), (~Y[m]).sum())
print("oracle per-song choice among {current, all-b, all-g}:", acc/len(Y))
