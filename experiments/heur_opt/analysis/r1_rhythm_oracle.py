"""Oracle-grid headroom from dumps. usage: r1_rhythm_oracle.py <split> <scale>"""
import sys, pickle, numpy as np
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
split, scale = sys.argv[1], sys.argv[2]
R = pickle.load(open(f"{SCR}/dump_{split}_{scale}.pkl", "rb"))
NAMES = ["kick","snare","y_tom","y_cym","b_tom","b_cym","g_tom","g_cym"]
def f1(tp, ne, nr): return 2*tp/max(1, ne+nr)
cat = lambda k: np.concatenate([r[k] for r in R])
bp, bflag, bt = cat("bp"), cat("bflag"), cat("bt")
rp, rfl = cat("rp"), cat("rflag_b")
NR = len(rp); TP = bflag.sum(); NE = len(bp)
print(f"base: tp {TP} ne {NE} nr {NR} F1 {f1(TP,NE,NR):.4f}")
g25 = lambda nm, g: np.minimum(cat("d4"+nm), cat("d3"+nm)) <= g
d4b, d3b, d4r, d3r = cat("d4b"), cat("d3b"), cat("d4r"), cat("d3r")
# per-song validity of beats (some songs have bad grids)
print("on-grid fraction (16th|triplet within g):")
for g in (0.015, 0.025, 0.04):
    ong_r = g25("r", g); ong_b = g25("b", g)
    print(f" g={g}: ref {ong_r.mean():.3f} | base TP {ong_b[bflag].mean():.3f} | base FP {ong_b[~bflag].mean():.3f} | ref missed {ong_r[~rfl].mean():.3f}"
          f" | 16th only: ref {(d4r<=g).mean():.3f} FP {(d4b<=g)[~bflag].mean():.3f} TP {(d4b<=g)[bflag].mean():.3f}")
print("oracle A: drop all base notes off the chart grid (16th|triplet):")
for g in (0.025, 0.04, 0.06, 0.08):
    keep = g25("b", g); tp = (bflag & keep).sum(); ne = keep.sum()
    print(f"  g={g}: F1 {f1(tp,ne,NR):.4f}  (dropped TP {(bflag&~keep).sum()}, dropped FP {(~bflag&~keep).sum()})")
print("oracle A': drop only FPs off-grid (perfect knowledge of which off-grid are TP -> keep TP) =  upper bound on FP removal:")
for g in (0.025, 0.04):
    keep = g25("b", g) | bflag
    print(f"  g={g}: F1 {f1(TP, keep.sum(), NR):.4f}")
print("oracle: remove ALL FPs:", f"{f1(TP,TP,NR):.4f}", " add ALL misses (cand perfect recall, FP unchanged):", f"{f1(NR,NE+NR-TP,NR):.4f}")
# per-class oracle A
print("per-class F1 base -> oracle A(g=0.04)  | FP share off-grid | FN on-grid share")
ong = g25("b", .04); ongr = g25("r", .04)
for c in range(8):
    m = bp == c; mr = rp == c
    tp = bflag[m].sum(); print(f" {NAMES[c]:7s} F1 {f1(tp,m.sum(),mr.sum()):.3f} -> {f1((bflag&ong)[m].sum(), ong[m].sum(), mr.sum()):.3f} | FP {(~bflag&m).sum():6d} offgrid {((~bflag&~ong)&m).sum()/max(1,(~bflag&m).sum()):.2f} | FN {(~rfl&mr).sum():6d} ongrid {(ongr&~rfl&mr).sum()/max(1,(~rfl&mr).sum()):.2f}")
# oracle B: add on-grid low-threshold candidates
lp, lfl, inb = cat("lp"), cat("lflag"), cat("inb")
for g in (0.015, 0.025, 0.04):
    og = g25("l", g)
    add = (~inb) & og
    tp = TP + (add & lfl).sum(); ne = NE + add.sum()
    print(f"oracle B (scale {scale}): add low-thr candidates on-grid g={g}: +{add.sum()} cands, {(add&lfl).sum()} TP -> F1 {f1(tp,ne,NR):.4f}")
    # joint: also drop off-grid base notes
    keep_b = g25("b", g)
    # base subset + add
    tp2 = (bflag & keep_b).sum() + (add & lfl).sum(); ne2 = keep_b.sum() + add.sum()
    print(f"      + drop off-grid base: F1 {f1(tp2,ne2,NR):.4f}")
# candidates only: any low-thr cand (not in base) precision
add = ~inb
print(f"new cands total {add.sum()}, of which TP {(add&lfl).sum()} ({(add&lfl).sum()/max(1,add.sum()):.3f}); on-grid(0.025) cand precision {((add&lfl)&g25('l',.025)).sum()/max(1,(add&g25('l',.025)).sum()):.3f} offgrid {((add&lfl)&~g25('l',.025)).sum()/max(1,(add&~g25('l',.025)).sum()):.3f}")
# FN categorisation
print("base FN categories (ref notes not matched):")
tot = (~rfl).sum(); rl = cat("rflag_l")
print(f"  FN {tot}; recovered by low-thr same-class cand {( ~rfl & rl).sum()} ({(~rfl & rl).sum()/tot:.2f})")
# by song-level: how many songs with dense pattern
