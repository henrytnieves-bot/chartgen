"""Kick FP analysis: IOI, kick2x membership, double-bass-run thinning oracle on chart grid."""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt"); import kit
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
split = sys.argv[1]
R = pickle.load(open(f"{SCR}/dump_{split}_0.5.pkl", "rb"))
k2 = {s.md5: np.asarray(s.chart["kick2x"], float) for s in kit.songs(split)}
NR = sum(len(r["rt"]) for r in R); TP = sum(r["bflag"].sum() for r in R); NE = sum(len(r["bt"]) for r in R)
f1 = lambda tp, ne: 2*tp/(ne+NR)
rows = []
for r in R:
    m = r["bp"] == 0; t = r["bt"][m]; fl = r["bflag"][m]
    prev = np.diff(t, prepend=-9); nxt = np.diff(t, append=9)
    kk = k2[r["md5"]]
    in2x = np.zeros(len(t), bool)
    if len(kk) and len(t):
        j = np.clip(np.searchsorted(kk, t), 1, len(kk)-1) if len(kk)>1 else np.zeros(len(t),int)
        in2x = np.minimum(abs(kk[j]-t), abs(kk[np.maximum(j-1,0)]-t)) <= 0.05
    rows.append((t, fl, prev, nxt, in2x, r))
fl = np.concatenate([x[1] for x in rows]); prev = np.concatenate([x[2] for x in rows]); nxt = np.concatenate([x[3] for x in rows]); in2x = np.concatenate([x[4] for x in rows])
print("kick est", len(fl), "TP", fl.sum(), "FP", (~fl).sum(), " FP in kick2x:", (in2x&~fl).sum(), f"({(in2x&~fl).sum()/(~fl).sum():.2f}); TP in kick2x {(in2x&fl).sum()}")
print("kick2x total in chart", sum(len(v) for v in k2.values()))
print("IOI-to-prev bins (ms): n, precision, share in kick2x")
bins=[0,0.08,0.11,0.14,0.17,0.2,0.25,0.35,0.5,9]
for a,b in zip(bins[:-1],bins[1:]):
    m=(prev>=a)&(prev<b); print(f" [{a*1000:.0f},{b*1000:.0f}) n {m.sum():7d} prec {fl[m].mean():.3f} kick2x {in2x[m].mean():.3f}")
# ref kick IOI hist
ri=np.concatenate([np.diff(r["rt"][r["rp"]==0]) for r in R]); 
print("ref kick IOI hist (ms bins same):", [int(((ri>=a)&(ri<b)).sum()) for a,b in zip(bins[:-1],bins[1:])])
# oracle: drop kick with prev IOI<tau (run second strokes) 
for tau in (0.12,0.14,0.16,0.18,0.2,0.25):
    drop = prev < tau
    tp = TP - (fl&drop).sum(); ne = NE - drop.sum()
    print(f"drop kicks with prev IOI<{tau}: F1 {f1(tp,ne):.4f}  (dropped TP {(fl&drop).sum()}, FP {(~fl&drop).sum()})")
# oracle: drop kicks that are in kick2x
d = in2x
print("oracle: drop est kicks matching kick2x times:", f"{f1(TP-(fl&d).sum(), NE-d.sum()):.4f}", " drop only the FP ones:", f"{f1(TP, NE-(d&~fl).sum()):.4f}")
