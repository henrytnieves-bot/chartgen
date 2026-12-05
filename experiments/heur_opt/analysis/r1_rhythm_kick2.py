"""Kick run thinning rules (double-bass 16th runs). Oracle chart grid vs absolute-IOI vs parity."""
import sys, pickle, numpy as np
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
R = pickle.load(open(f"{SCR}/dump_{sys.argv[1]}_0.5.pkl", "rb"))
MINRUN = int(sys.argv[2])
NR = sum(len(r["rt"]) for r in R); TP = sum(r["bflag"].sum() for r in R); NE = sum(len(r["bt"]) for r in R)
f1 = lambda tp, ne: 2*tp/(ne+NR)
def runs(t, thr):
    """index runs where consecutive IOI < thr (thr scalar or array per gap)"""
    brk = np.nonzero(np.diff(t) >= thr)[0] + 1 if np.isscalar(thr) else np.nonzero(np.diff(t) >= thr[1:])[0]+1
    return np.split(np.arange(len(t)), brk)
def evalrule(mode, k, par):
    dtp = dne = 0
    for r in R:
        m = np.nonzero(r["bp"] == 0)[0]; t = r["bt"][m]; fl = r["bflag"][m]
        if len(t) < 3: continue
        beats = r["beats"]
        i = np.clip(np.searchsorted(beats, t, side="right")-1, 0, len(beats)-2); bl = (beats[i+1]-beats[i]) if len(beats)>2 else np.full(len(t),.5)
        thr = k * bl / 4 if mode == "grid" else k
        rs = runs(t, thr if np.isscalar(thr) else thr)
        drop = np.zeros(len(t), bool)
        for ru in rs:
            if len(ru) < MINRUN: continue  # need >=3 notes in run
            if par == "first":
                drop[ru[1::2]] = True
            elif par == "oracle":  # choose parity that loses fewer TP / more FP
                a, b = ru[1::2], ru[0::2]
                da = fl[a].sum()-0.5*(~fl[a]).sum()*1; db = fl[b].sum()-0.5*(~fl[b]).sum()*1
                drop[a if (fl[a].sum()-(~fl[a]).sum()) <= (fl[b].sum()-(~fl[b]).sum()) else b] = True
            elif par == "strength":  # drop the weaker parity by activation strength is not stored -> use grid-phase
                pass
        dtp += (fl & drop).sum(); dne += drop.sum()
    return f1(TP-dtp, NE-dne), dtp, dne
print("base", f1(TP, NE))
for mode, ks in (("grid", [1.2, 1.35, 1.6, 2.1]), ("abs", [0.1, 0.13, 0.16, 0.2])):
    for k in ks:
        for par in ("first", "oracle"):
            F, a, b = evalrule(mode, k, par); print(f"{mode} k={k} parity={par}: F1 {F:.4f}  dropped TP {a} FP {b-a}")
