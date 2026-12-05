"""Gap fill in steady patterns: oracle headroom (ref holes) and audio-only rule (base notes spacing d,d,2d,d,d -> add low-thr cand at midpoint)."""
import sys, pickle, numpy as np
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
split, scale = sys.argv[1], sys.argv[2]
R = pickle.load(open(f"{SCR}/dump_{split}_{scale}.pkl", "rb"))
NAMES = ["kick","snare","y_tom","y_cym","b_tom","b_cym","g_tom","g_cym"]
NR = sum(len(r["rt"]) for r in R); TP = sum(r["bflag"].sum() for r in R); NE = sum(len(r["bt"]) for r in R)
f1 = lambda tp, ne: 2*tp/(ne+NR)
# oracle: FN holes in ref patterns
holes = np.zeros(8, int); fn = np.zeros(8, int)
for r in R:
    for c in range(8):
        m = np.nonzero(r["rp"] == c)[0]; t = r["rt"][m]; fl = r["rflag_b"][m]
        if len(t) < 3: continue
        g1 = t[1:-1]-t[:-2]; g2 = t[2:]-t[1:-1]
        hole = (~fl[1:-1]) & fl[:-2] & fl[2:] & (np.abs(g1-g2) < 0.2*np.minimum(g1, g2)) & (g1 < 0.6)
        holes[c] += hole.sum(); fn[c] += (~fl).sum()
print("FN that are single holes between two detected same-class ref notes at equal spacing (<0.6s):")
for c in range(8): print(f"  {NAMES[c]:7s} holes {holes[c]:6d} of FN {fn[c]:6d} ({holes[c]/max(1,fn[c]):.2f})")
print(f"oracle fill all holes (no new FP): F1 {f1(TP+holes.sum(), NE+holes.sum()):.4f} vs base {f1(TP,NE):.4f}")
# audio-only rule
for tolfrac in (0.15, 0.25):
  for tol in (0.03, 0.05):
    add_tp = np.zeros(8, int); add_n = np.zeros(8, int)
    for r in R:
        for c in range(8):
            bi = np.nonzero(r["bp"] == c)[0]; bt = r["bt"][bi]
            ci = np.nonzero((r["lp"] == c) & ~r["inb"])[0]; ct = r["lt"][ci]; cf = r["lflag"][ci]
            if len(bt) < 4 or not len(ct): continue
            g = np.diff(bt)  # g[i] between bt[i], bt[i+1]
            # pattern: g[i-1] ~ g[i+1] ~ d, g[i] ~ 2d
            i = np.arange(1, len(g)-1)
            d = 0.5*(g[i-1]+g[i+1])
            ok = (np.abs(g[i-1]-g[i+1]) < tolfrac*d) & (np.abs(g[i]-2*d) < tolfrac*2*d) & (d < 0.45) & (d > 0.08)
            mid = 0.5*(bt[i[ok]] + bt[i[ok]+1])
            if not len(mid): continue
            j = np.clip(np.searchsorted(ct, mid), 1, len(ct)-1) if len(ct) > 1 else np.zeros(len(mid), int)
            if len(ct) > 1:
                dj = np.minimum(abs(ct[j]-mid), abs(ct[j-1]-mid)); jj = np.where(abs(ct[j]-mid) <= abs(ct[j-1]-mid), j, j-1)
            else:
                dj = abs(ct[0]-mid); jj = np.zeros(len(mid), int)
            sel = np.unique(jj[dj <= tol])
            add_n[c] += len(sel); add_tp[c] += cf[sel].sum()
    print(f"audio-only gapfill (spacing tol {tolfrac}, mid tol {tol}): adds {add_n.sum()} TP {add_tp.sum()} prec {add_tp.sum()/max(1,add_n.sum()):.3f} -> F1 {f1(TP+add_tp.sum(), NE+add_n.sum()):.4f}  per-class prec", {NAMES[c]: round(add_tp[c]/max(1,add_n[c]),2) for c in range(8)})
