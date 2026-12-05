"""Step 1: table of sub-threshold g_cym peaks (checkpoint B cached probs) with what the model charted there, the kinds of crash
support and whether a human crash-like cymbal sits within 50 ms.  usage: hyst_table.py <tune_small|holdout_small|val>
-> /Volumes/maxone/chartgen/post/hyst/table_<split>.pkl, plus human green gap stats."""
import sys, pickle
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
from crash_data import load
import streams_lib as L
from chartgen.events import candidates
from chartgen.labels import Pad
from chartgen.tempo import Grid
from chartgen import post_crashrun as H
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
OUT = L.POST / "hyst"
FPS = 100.0

def near(t, ref, tol):
    if len(ref) == 0: return np.zeros(len(t), bool)
    i = np.searchsorted(ref, t); a = np.abs(t - ref[np.clip(i, 0, len(ref) - 1)]); b = np.abs(t - ref[np.clip(i - 1, 0, len(ref) - 1)])
    return np.minimum(a, b) <= tol

def build(split, floor=0.15):
    rows = []; gaps = []
    for si, sg in enumerate(load(split)):
        P = sg["probs"].astype(np.float32); grid = Grid(sg["knots"], [], [])
        notes = L.model_notes(P, TH, grid)
        nt = lambda pads: np.sort(np.array([n.time for n in notes if int(n.pad) in pads], float))
        C = nt((7,)); Ty = nt((3,)); Tb = nt((5,)); Ts = nt((1,)); Tk = nt((0,)); Tt = nt((2, 4, 6)); Tgt = nt((6,))
        ht, hp = sg["htimes"], sg["hpads"]
        hg = np.sort(ht[hp == 7]); hbg = np.sort(ht[np.isin(hp, [5, 7])]); hy = np.sort(ht[hp == 3]); hb = np.sort(ht[hp == 5])
        gaps.append(np.diff(hg))
        cand = candidates(P, floor=floor)[:, 7]
        fr = np.flatnonzero(cand & (P[:, 7] >= floor))
        t = fr / FPS
        keep = ~near(t, C, 0.03)  # a charted crash within 30 ms means this peak is part of it
        fr, t = fr[keep], t[keep]
        if len(fr) == 0: continue
        R = {"above": P[fr, 7] >= TH[7], "song": np.full(len(fr), si), "t": t, "p": P[fr, 7],
             "pb": np.array([P[max(0, f - 2):f + 3, 5].max() for f in fr]), "py": np.array([P[max(0, f - 2):f + 3, 3].max() for f in fr]),
             "c_y": near(t, Ty, 0.06), "c_b": near(t, Tb, 0.06), "c_sn": near(t, Ts, 0.06), "c_k": near(t, Tk, 0.06), "c_tom": near(t, Tt, 0.06), "c_gtom": near(t, Tgt, 0.06),
             "h_g": near(t, hg, 0.05), "h_bg": near(t, hbg, 0.05), "h_y": near(t, hy, 0.05), "h_b": near(t, hb, 0.05)}
        R["c_none"] = ~(R["c_y"] | R["c_b"] | R["c_sn"] | R["c_k"] | R["c_tom"])
        # support (confident crashes only, no chaining)
        R["dprox"] = H.prox_dist(t, C)
        R["lat_k"], R["lat_dev"], R["lat_per"], R["lat_run"] = H.lattice_fit(t, C)
        R["pby"] = R["py"]; R["pyc"] = near(t, Ty, 0.06) * 1.0
        R["kind"] = H.kind_match(t, C, Ts, Tk, 4.0)
        R["dprev"] = np.array([ (x - C[C < x].max()) if (C < x).any() else 99 for x in t]); R["dnext"] = np.array([ (C[C > x].min() - x) if (C > x).any() else 99 for x in t])
        # chained: fixpoint with all sub-threshold peaks p >= 0.25 as candidates
        rows.append(R)
    T = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    return T, np.concatenate(gaps)

if __name__ == "__main__":
    T, gaps = build(sys.argv[1])
    pickle.dump((T, gaps), open(OUT / f"table_{sys.argv[1]}.pkl", "wb"))
    print(sys.argv[1], len(T["t"]), "candidates; human green gaps", len(gaps))
