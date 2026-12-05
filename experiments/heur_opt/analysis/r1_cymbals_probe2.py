"""Probes: timing shift for HH/CY; grid hole-filling for the HH stream (regularity prior); drop isolated weak HH."""
import sys, time, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import HH, CY
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
SONGS = kit.songs(split)
def run(name, pred):
    r = kit.evaluate(pred, SONGS); pc = r["per_class"]
    print(f"{name:40s} f1 {r['f1']:.4f} 1tom {r['one_tom_f1']:.4f} | y_cym {pc['y_cym']['f1']:.3f} (p{pc['y_cym']['p']:.2f} r{pc['y_cym']['r']:.2f}) b_cym {pc['b_cym']['f1']:.3f} g_cym {pc['g_cym']['f1']:.3f}", flush=True)
def mk(hook=None, shift=None):
    def predict(song):
        P = dict(base.P)
        if shift: P["shift"] = shift
        hits = base.detect(song, P)
        if hook: hits = hook(song, hits)
        return base.post(song, base.kick_snare(song, hits) + base.toms(song, hits) + base.cymbals(song, hits, P), P)
    return predict
def fill(cls, tol, minact_frac, maxmult=2, lo=0.09, hi=0.5):
    """insert a midpoint hit between consecutive hits of class cls when gap ~ 2x the median of the neighbouring IOIs"""
    def hook(song, hits):
        t, s = hits[cls]
        if len(t) < 6: return hits
        gap = np.diff(t); new = []
        for i in range(2, len(gap) - 2):
            loc = np.median(np.r_[gap[i-2:i], gap[i+1:i+3]])
            if lo <= loc <= hi and abs(gap[i] - 2 * loc) <= tol * 2 * loc and abs(gap[i-1] - loc) <= tol * loc and abs(gap[i+1] - loc) <= tol * loc:
                tm = t[i] + gap[i] / 2; f = int(round(tm * 100))
                if song.act[f, cls] >= minact_frac: new.append((tm, song.act[f, cls]))
        if new:
            nt = np.r_[t, [x[0] for x in new]]; ns = np.r_[s, [x[1] for x in new]]; o = np.argsort(nt)
            hits = dict(hits); hits[cls] = (nt[o], ns[o])
        return hits
    return hook
run("base", mk())
for sh in (0.005, 0.01):
    run(f"shift HH,CY +{sh}", mk(shift=[0, 0, 0, sh, sh]))
run("shift HH,CY +0.005 BD/SD/TT too", mk(shift=[0.005] * 5))
for mf in (0.0, 0.03, 0.08):
    for tol in (0.15, 0.25):
        run(f"fill HH holes tol={tol} minact={mf}", mk(fill(HH, tol, mf)))
run("fill CY holes tol=0.25 minact=0.03", mk(fill(CY, 0.25, 0.03)))
