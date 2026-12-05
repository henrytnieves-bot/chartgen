"""Right-time-wrong-pad headroom by confusion group, and whether rhythmic regularity separates ride vs crash."""
import sys, os, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import kit
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"
R = pickle.load(open(f"{SCR}/dump_{sys.argv[1]}_0.5.pkl", "rb"))
M = np.zeros((9, 9), np.int64)
for r in R:
    M += kit.confusion(kit.Events(r["bt"], r["bp"].astype(np.int8)), kit.Events(r["rt"], r["rp"].astype(np.int8)))
NR = M[:8].sum(); NE = M[:, :8].sum(); TP = np.trace(M[:8, :8])
f1 = lambda tp, ne: 2*tp/(ne+NR)
print("base F1", f1(TP, NE), "NR", NR, "NE", NE)
NAMES = ["kick","snare","y_tom","y_cym","b_tom","b_cym","g_tom","g_cym"]
cym = [3,5,7]; tom = [2,4,6]
def grp(rows, cols): return sum(M[i, j] for i in rows for j in cols if i != j)
groups = {"cym<->cym wrong colour": grp(cym, cym), "tom<->tom wrong lane": grp(tom, tom), "tom<->cym same/other lane": grp(tom, cym)+grp(cym, tom),
          "kick/snare <-> hand": grp([0,1], cym+tom+[0,1])+grp(cym+tom, [0,1]) }
tot_wrong = 0
for k, v in groups.items():
    print(f"{k:32s} n={v:7d}  oracle relabel -> F1 {f1(TP+v, NE):.4f} (+{f1(TP+v,NE)-f1(TP,NE):.4f})")
print("pure misses (ref no est):", M[:8, 8].sum(), " pure extras:", M[8, :8].sum())
print("cym->cym matrix rows ref cols est (y,b,g cym):\n", M[np.ix_(cym, cym)])
print("extras by est class:", dict(zip(NAMES, M[8, :8])), "\nmisses by ref class:", dict(zip(NAMES, M[:8, 8])))
