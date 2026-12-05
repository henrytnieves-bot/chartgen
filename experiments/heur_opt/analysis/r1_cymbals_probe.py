"""Cheap rule probes on tune_small (or given split). Each variant replaces base.cymbals / thresholds."""
import sys, copy, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import Pad, HH, CY
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
SONGS = kit.songs(split)

def mkpredict(cym_fn, th=None, hh_post=None):
    def predict(song):
        P = dict(base.P)
        if th: P["th"] = th
        hits = base.detect(song, P)
        if hh_post: hits = hh_post(song, hits)
        return base.post(song, base.kick_snare(song, hits) + base.toms(song, hits) + cym_fn(song, hits, P), P)
    return predict

def ride_neighbor(x, k, hhmax=None):
    def f(song, hits, P):
        out = [(t, 3, s) for t, s in zip(*hits[HH])]
        cy, hh = hits[CY][0], hits[HH][0]
        for i, (t, s) in enumerate(zip(*hits[CY])):
            prev = t - cy[i - 1] if i > 0 else 9; nxt = cy[i + 1] - t if i + 1 < len(cy) else 9
            ride = min(prev, nxt) <= x and (np.sum(np.abs(cy - t) <= 1.0) >= k)
            if hhmax is not None: ride = ride and np.sum(np.abs(hh - t) <= 1.0) <= hhmax
            out.append((t, 5 if ride else 7, s))
        return out
    return f

def run(name, pred):
    t0 = time.time(); r = kit.evaluate(pred, SONGS); pc = r["per_class"]
    print(f"{name:34s} f1 {r['f1']:.4f} 1tom {r['one_tom_f1']:.4f} lane {r['lane_f1']:.4f} | y_cym {pc['y_cym']['f1']:.3f} b_cym {pc['b_cym']['f1']:.3f} g_cym {pc['g_cym']['f1']:.3f} ({time.time()-t0:.0f}s)", flush=True)

run("base", mkpredict(base.cymbals))
for hh in (0.10, 0.14, 0.18, 0.26):
    run(f"th_HH={hh}", mkpredict(base.cymbals, [0.22, 0.24, 0.32, hh, 0.30]))
for cy in (0.18, 0.24, 0.38):
    run(f"th_CY={cy}", mkpredict(base.cymbals, [0.22, 0.24, 0.32, 0.22, cy]))
for x in (0.4, 0.7, 1.0):
    for k in (2, 3, 4):
        run(f"ride_nb x={x} k={k} nohhcond", mkpredict(ride_neighbor(x, k)))
for x in (0.7,):
    run(f"ride_nb x={x} k=3 hhmax=1", mkpredict(ride_neighbor(x, 3, 1)))
    run(f"ride_nb x={x} k=2 hhmax=3", mkpredict(ride_neighbor(x, 2, 3)))
