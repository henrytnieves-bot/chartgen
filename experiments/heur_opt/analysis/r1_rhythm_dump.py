"""Dump per-song candidate notes (base heuristic at thr x scale) with match flags + oracle-grid distances.
usage: r1_rhythm_dump.py <split> [scale]"""
import sys, os, pickle, copy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import kit, base
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_rhythm"

def match_flags(et, rt, tol=0.05):
    """two-pointer greedy (same as kit.confusion same-class): returns est_tp flags, ref_tp flags"""
    eu = np.zeros(len(et), bool); ru = np.zeros(len(rt), bool)
    i = j = 0
    while i < len(et) and j < len(rt):
        d = et[i] - rt[j]
        if abs(d) <= tol: eu[i] = ru[j] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return eu, ru

def grid_dist(t, beats):
    """seconds to nearest 16th-grid (S=4) and nearest triplet-grid (S=3) point; also beat frac phase and beat len"""
    t = np.asarray(t)
    i = np.clip(np.searchsorted(beats, t, side="right") - 1, 0, len(beats) - 2)
    bl = beats[i + 1] - beats[i]
    f = (t - beats[i]) / bl
    out = []
    for S in (4, 3):
        x = f * S
        out.append(np.abs(x - np.round(x)) / S * bl)
    return out[0], out[1], f, bl

def main(split, scale):
    P = copy.deepcopy(base.P)
    Plow = copy.deepcopy(base.P); Plow["th"] = [x * scale for x in P["th"]]
    recs = []
    with kit.cpu_slots(1):
        for s in kit.songs(split):
            a = s.blind()
            b = base.predict(a, P); lo = base.predict(a, Plow)
            ref = s.ref; beats = np.asarray(s.chart["beats"], float)
            r = dict(md5=s.md5, secs=s.seconds, beats=beats, rt=ref.times, rp=ref.pads.astype(int),
                     bt=b.times, bp=b.pads.astype(int),
                     lt=lo.times, lp=lo.pads.astype(int), ls=lo.probs if lo.probs is not None else None)
            # flags
            lflag = np.zeros(len(lo.times), bool); bflag = np.zeros(len(b.times), bool)
            rflag_b = np.zeros(len(ref.times), bool); rflag_l = np.zeros(len(ref.times), bool)
            inb = np.zeros(len(lo.times), bool)
            for c in range(8):
                ei = np.nonzero(b.pads == c)[0]; li = np.nonzero(lo.pads == c)[0]; ri = np.nonzero(ref.pads == c)[0]
                e, rr = match_flags(b.times[ei], ref.times[ri]); bflag[ei] = e; rflag_b[ri] = rr
                e, rr = match_flags(lo.times[li], ref.times[ri]); lflag[li] = e; rflag_l[ri] = rr
                # candidate in base?
                bt = b.times[ei]
                if len(bt) and len(li):
                    k = np.clip(np.searchsorted(bt, lo.times[li]), 1, len(bt) - 1) if len(bt) > 1 else np.zeros(len(li), int)
                    d = np.minimum(np.abs(bt[k] - lo.times[li]), np.abs(bt[np.maximum(k - 1, 0)] - lo.times[li]))
                    inb[li] = d < 0.006
            r.update(lflag=lflag, bflag=bflag, rflag_b=rflag_b, rflag_l=rflag_l, inb=inb)
            for nm, tt in (("l", lo.times), ("b", b.times), ("r", ref.times)):
                d4, d3, f, bl = grid_dist(tt, beats) if len(beats) > 2 else (tt * 9, tt * 9, tt, tt)
                r["d4" + nm], r["d3" + nm] = d4, d3; r["bl" + nm] = bl
            recs.append(r); s.free()
    pickle.dump(recs, open(f"{SCR}/dump_{split}_{scale}.pkl", "wb"))
    tp = sum(r["bflag"].sum() for r in recs); ne = sum(len(r["bt"]) for r in recs); nr = sum(len(r["rt"]) for r in recs)
    print("base micro F1 from flags", 2 * tp / (ne + nr), "n_songs", len(recs), "low-run n", sum(len(r["lt"]) for r in recs), "base n", ne)

if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.5)
