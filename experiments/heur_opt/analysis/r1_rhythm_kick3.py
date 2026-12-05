"""Kick-run thinning prototype on tune_small/tune: parity chosen by (a) first, (b) activation strength, (c) est-grid alignment, (d) chart-grid (oracle), (e) oracle-parity."""
import sys, os, copy, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import kit, base
from r1_rhythm_dump import match_flags
from r1_rhythm_tempo import est_beats
split = sys.argv[1]; THR = float(sys.argv[2]) if len(sys.argv) > 2 else 0.13
def runs(t, thr):
    return np.split(np.arange(len(t)), np.nonzero(np.diff(t) >= thr)[0] + 1)
def grid_pen(t, beats_est):  # distance to nearest 8th of est grid, in units of 8th
    pass
tot = {k: [0, 0] for k in ("base", "first", "strength", "estgrid", "chartgrid", "oracle")}; NR = 0
with kit.cpu_slots(1):
    for s in kit.songs(split):
        a = s.blind(); ev = base.predict(a); ref = s.ref; NR += len(ref)
        t = ev.times; pad = ev.pads; pr = ev.probs
        flag = np.zeros(len(t), bool)
        for c in range(8):
            ei = np.nonzero(pad == c)[0]; ri = np.nonzero(ref.pads == c)[0]
            flag[ei] = match_flags(t[ei], ref.times[ri])[0]
        tot["base"][0] += flag.sum(); tot["base"][1] += len(t)
        kidx = np.nonzero(pad == 0)[0]; kt = t[kidx]; kfl = flag[kidx]; kpr = pr[kidx]
        eb = est_beats(s.act); beats = np.asarray(s.chart["beats"], float)
        def est_phase(tt):  # fraction of est period (8th-level) from est beat grid
            out = np.full(len(tt), 0.5)
            for i, x in enumerate(tt):
                best = None
                for (w0, L, t0, st, e) in eb:
                    if w0 <= x*100 < w0 + 400:
                        p = ((x*100 - w0 - t0) / (L/2)) % 1.0; out[i] = min(p, 1-p); break
            return out
        def chart_phase(tt):
            i = np.clip(np.searchsorted(beats, tt, side="right")-1, 0, len(beats)-2); bl = beats[i+1]-beats[i]
            f = ((tt-beats[i])/bl*2) % 1.0; return np.minimum(f, 1-f)
        ep = est_phase(kt) if len(kt) else kt; cp = chart_phase(kt) if len(kt) and len(beats) > 2 else np.zeros(len(kt))
        drops = {k: np.zeros(len(kt), bool) for k in ("first", "strength", "estgrid", "chartgrid", "oracle")}
        for ru in runs(kt, THR):
            if len(ru) < 3: continue
            A, B = ru[0::2], ru[1::2]
            drops["first"][B] = True
            drops["strength"][B if kpr[A].mean() >= kpr[B].mean() else A] = True
            drops["estgrid"][B if ep[A].mean() <= ep[B].mean() else A] = True
            drops["chartgrid"][B if cp[A].mean() <= cp[B].mean() else A] = True
            drops["oracle"][B if (kfl[A].sum()-(~kfl[A]).sum()) >= (kfl[B].sum()-(~kfl[B]).sum()) else A] = True
        for k, d in drops.items():
            tot[k][0] += flag.sum() - (kfl & d).sum(); tot[k][1] += len(t) - d.sum()
        s.free()
for k, (tp, ne) in tot.items():
    print(f"thr {THR} {split} {k:10s} F1 {2*tp/(ne+NR):.4f}")
