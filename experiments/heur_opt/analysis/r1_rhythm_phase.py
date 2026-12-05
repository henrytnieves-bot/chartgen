"""Metrical-position distribution of ref / base TP / FP / FN per class and oracle per-song-per-class subdivision-level filter."""
import sys, pickle, numpy as np
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
R = pickle.load(open(f"{SCR}/dump_{sys.argv[1]}_0.5.pkl", "rb"))
NAMES = ["kick","snare","y_tom","y_cym","b_tom","b_cym","g_tom","g_cym"]
def f1(tp, ne, nr): return 2*tp/max(1, ne+nr)
def phase_cls(t, beats, tol=0.03):
    """0 beat,1 offbeat8th,2 16th(.25/.75),3 triplet(1/3,2/3),4 other"""
    i = np.clip(np.searchsorted(beats, t, side="right") - 1, 0, len(beats) - 2)
    bl = beats[i+1]-beats[i]; f = (t-beats[i])/bl
    d = lambda x: np.abs(f - x) * bl
    fr = f - np.floor(f + 1e-9)
    def dd(x): return np.minimum(np.abs(fr - x), np.abs(fr - x - 1)) * bl
    c = np.full(len(t), 4)
    c[(dd(1/3) <= tol) | (dd(2/3) <= tol)] = 3
    c[(dd(.25) <= tol) | (dd(.75) <= tol)] = 2
    c[dd(.5) <= tol] = 1
    c[np.minimum(dd(0), dd(1)) <= tol] = 0
    return c
PH = ["beat","8th","16th","trip","other"]
for r in R:
    r["pb"] = phase_cls(r["bt"], r["beats"]) if len(r["beats"])>2 and len(r["bt"]) else np.zeros(len(r["bt"]),int)+4
    r["pr"] = phase_cls(r["rt"], r["beats"]) if len(r["beats"])>2 and len(r["rt"]) else np.zeros(len(r["rt"]),int)+4
cat = lambda k: np.concatenate([r[k] for r in R])
bp, bfl, pb, rp, rfl, pr = cat("bp"), cat("bflag"), cat("pb"), cat("rp"), cat("rflag_b"), cat("pr")
print("phase distribution (fractions) per class: rows=ref | est TP | est FP | ref FN ; cols", PH)
for c in range(8):
    out=[]
    for nm, m, ph in (("ref", rp==c, pr), ("TP", (bp==c)&bfl, pb), ("FP", (bp==c)&~bfl, pb), ("FN", (rp==c)&~rfl, pr)):
        h = np.bincount(ph[m], minlength=5)/max(1,m.sum()); out.append(nm+" "+" ".join(f"{x:.2f}" for x in h))
    print(f"{NAMES[c]:7s}", " | ".join(out))
# precision per phase for each class (base)
print("base precision / ref recall by phase (all classes):")
for k in range(5):
    m=pb==k; mr=pr==k
    print(f" {PH[k]:6s} est n {m.sum():8d} prec {bfl[m].mean():.3f} | ref n {mr.sum():8d} recall {rfl[mr].mean():.3f}")
# oracle per song per class: choose among level filters
levels = {"all":[0,1,2,3,4], "no_other":[0,1,2,3], "beat+8th+trip":[0,1,3], "beat+8th+16th":[0,1,2], "beat+8th":[0,1], "beat":[0]}
tot_tp=tot_ne=0; NR=len(rp); gain_by_class=np.zeros((8,3)); choice=np.zeros((8,len(levels)),int)
for r in R:
    for c in range(8):
        m = r["bp"]==c; nrc=(r["rp"]==c).sum()
        best=None
        for li,(ln,ks) in enumerate(levels.items()):
            keep = m & np.isin(r["pb"], ks)
            tp=(r["bflag"]&keep).sum(); ne=keep.sum()
            # per-class optimum of local F1 contribution: maximise tp - 0.5*F*(ne+nr) with F~0.73 (global), i.e. marginal value
            val = tp - 0.5*0.73*(ne)
            if best is None or val>best[0]: best=(val,tp,ne,li)
        tot_tp+=best[1]; tot_ne+=best[2]; choice[c,best[3]]+=1
        gain_by_class[c]+= (best[1],best[2],nrc)
print("oracle per-song per-class level filter: F1", f1(tot_tp,tot_ne,NR), " (base", f1(bfl.sum(),len(bp),NR),")")
print("choice histogram per class (levels:", list(levels), ")"); print(choice)
for c in range(8):
    m=bp==c; print(NAMES[c], f"base {f1(bfl[m].sum(),m.sum(),(rp==c).sum()):.3f} -> oracle {f1(*gain_by_class[c][[0]], gain_by_class[c][1], gain_by_class[c][2]):.3f}")
