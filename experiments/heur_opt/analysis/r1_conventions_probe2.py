"""kick extras: relation to kick2x, IOI, strength, song-level; plus F1 for rules dropping kicks."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
D = pickle.load(open("/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/tune.pkl", "rb"))
def match(et, rt, tol=0.05):
    """greedy sorted matching -> bool mask of matched est"""
    m = np.zeros(len(et), bool); i = j = 0
    while i < len(et) and j < len(rt):
        d = et[i]-rt[j]
        if abs(d) <= tol: m[i] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return m
rows = []
tot_k = dict(tp=0, ext=0, ext_k2=0, ext_nearref=0, nref=0, nref_k2=0, nsong_k2=0)
for d in D:
    t, p, pr = d["post"]; rt, rp = d["ref"]
    kt = t[p == 0]; ks = pr[p == 0]; rk = np.sort(rt[rp == 0]); k2 = np.sort(d["kick2x"])
    m = match(kt, rk)
    ioi_prev = np.r_[9, np.diff(kt)]; ioi_next = np.r_[np.diff(kt), 9]
    ioi = np.minimum(ioi_prev, ioi_next)
    near_k2 = np.array([len(k2) and np.min(np.abs(k2 - x)) <= 0.05 for x in kt]) if len(k2) else np.zeros(len(kt), bool)
    # near a ref kick within 50-120ms (double / flam)
    for a in range(len(kt)):
        rows.append((m[a], near_k2[a], ioi[a], ks[a], len(k2) > 0, d["md5"]))
R = np.array([(r[0], r[1], r[2], r[3], r[4]) for r in rows], float)
m, nk2, ioi, st, has = R.T
print("kick est", len(R), "tp", int(m.sum()), "extras", int((1-m).sum()))
ex = m == 0
print("extras near kick2x:", int((ex & (nk2 == 1)).sum()), " extras in songs with kick2x:", int((ex & (has == 1)).sum()), " extras in songs w/o kick2x:", int((ex & (has == 0)).sum()))
print("precision of kick: songs with kick2x", m[has == 1].mean(), " without", m[has == 0].mean())
for lo, hi in [(0, .1), (.1, .13), (.13, .16), (.16, .2), (.2, .3), (.3, 9)]:
    s = (ioi >= lo) & (ioi < hi)
    print(f"IOI [{lo},{hi}) n={int(s.sum())} precision {m[s].mean():.3f}")
for lo, hi in [(0, .3), (.3, .4), (.4, .5), (.5, .7), (.7, .9), (.9, 2)]:
    s = (st >= lo) & (st < hi)
    print(f"strength [{lo},{hi}) n={int(s.sum())} precision {m[s].mean():.3f}")
# per-song kick precision/recall spread
ps = []
for d in D:
    t, p, pr = d["post"]; rt, rp = d["ref"]
    kt = t[p == 0]; rk = np.sort(rt[rp == 0]); mm = match(kt, rk)
    ps.append((len(kt), mm.sum(), len(rk)))
ps = np.array(ps)
prec = ps[:, 1] / np.maximum(ps[:, 0], 1)
print("songs with kick precision<0.5:", int((prec < .5).sum()), "extras in them:", int((ps[prec < .5, 0] - ps[prec < .5, 1]).sum()), "of", int((ps[:,0]-ps[:,1]).sum()))
print("songs with kick est/ref ratio >1.5:", int((ps[:,0] > 1.5*np.maximum(ps[:,2],1)).sum()))
# ref kick count==0 songs
print("songs with 0 ref kicks:", int((ps[:,2]==0).sum()), "est kicks there", int(ps[ps[:,2]==0,0].sum()))
