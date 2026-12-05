"""Probe: HH/CY mutual exclusion within w s (charts have <4% simultaneous y + b/g)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import HH, CY
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
S = kit.songs(split)
def excl(w, bias):
    def hook(song, hits):
        (th, sh), (tc, sc) = hits[HH], hits[CY]
        if not len(th) or not len(tc): return hits
        dh = np.abs(th[:, None] - tc[None, :]) <= w
        kh = np.ones(len(th), bool); kc = np.ones(len(tc), bool)
        for i, j in zip(*np.nonzero(dh)):
            if sh[i] * bias >= sc[j]: kc[j] = False
            else: kh[i] = False
        hits = dict(hits); hits[HH] = (th[kh], sh[kh]); hits[CY] = (tc[kc], sc[kc]); return hits
    return hook
def mk(hook):
    def p(song):
        hits = base.detect(song)
        if hook: hits = hook(song, hits)
        return base.post(song, base.kick_snare(song, hits) + base.toms(song, hits) + base.cymbals(song, hits))
    return p
for name, h in [("base", None)] + [(f"excl w={w} bias={b}", excl(w, b)) for w in (0.03, 0.05, 0.08) for b in (0.7, 1.0, 1.5)]:
    r = kit.evaluate(mk(h), S); pc = r["per_class"]
    print(f"{name:26s} f1 {r['f1']:.4f} 1tom {r['one_tom_f1']:.4f} y {pc['y_cym']['f1']:.3f} b {pc['b_cym']['f1']:.3f} g {pc['g_cym']['f1']:.3f}", flush=True)
