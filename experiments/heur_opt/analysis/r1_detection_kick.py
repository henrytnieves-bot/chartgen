"""Kick double-bass probes on a split. usage: r1_detection_kick.py <split> [n]. ANALYSIS (gap stats use ref); rule prototypes use audio only."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, kit, base
from kit import BD, Pad

def drop_fast(t, s, g, mode="seq"):
    """audio-only rule: walking through kick onsets, drop an onset closer than g seconds to the previous KEPT one."""
    if not len(t): return np.ones(0, bool)
    keep = np.ones(len(t), bool); last = t[0]
    for i in range(1, len(t)):
        if t[i] - last < g: keep[i] = False
        else: last = t[i]
    return keep

def drop_alt(t, s, g):
    """within runs of consecutive gaps < g, keep every other onset (1st, 3rd, ...)."""
    keep = np.ones(len(t), bool); run = 0
    for i in range(1, len(t)):
        if t[i] - t[i - 1] < g: run += 1; keep[i] = (run % 2 == 0)
        else: run = 0
    return keep

def make_pred(rule, g):
    def pred(song):
        hits = base.detect(song); t, s = hits[BD]
        k = rule(t, s, g); hits = dict(hits); hits[BD] = (t[k], s[k])
        return base.post(song, base.kick_snare(song, hits) + base.toms(song, hits) + base.cymbals(song, hits))
    return pred

if __name__ == "__main__":
    sl = kit.songs(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
    # gap stats
    gp, gf = [], []
    for s in sl[:300]:
        t = kit.peaks(s.act[:, BD], 0.22); k2 = s.chart["kick2x"]; ref = s.ref.times[s.ref.pads == 0]
        for i in range(1, len(t)):
            m = np.min(np.abs(ref - t[i])) <= .05 if len(ref) else False
            n2 = len(k2) and np.min(np.abs(k2 - t[i])) <= .05
            (gp if m else gf).append((t[i] - t[i - 1], bool(n2)))
        s.free()
    gp, gf = np.array(gp), np.array(gf)
    print("gap-to-prev-detection (ms): bins, TP count, FP count, FP-that-are-kick2x")
    for lo, hi in [(0, 80), (80, 100), (100, 120), (120, 140), (140, 160), (160, 180), (180, 200), (200, 250), (250, 300), (300, 500), (500, 5000)]:
        a = ((gp[:, 0] * 1000 >= lo) & (gp[:, 0] * 1000 < hi)).sum(); b = ((gf[:, 0] * 1000 >= lo) & (gf[:, 0] * 1000 < hi))
        print(f"  {lo:4d}-{hi:4d}: TP {a:6d}  FP {b.sum():6d}  FP_k2x {int(gf[b, 1].sum()):6d}  precision {a/max(a+b.sum(),1):.3f}")
    print("base:", kit.summary(kit.evaluate(make_pred(lambda t, s, g: np.ones(len(t), bool), 0), sl)).split("\n")[0])
    for name, rule in (("seq", drop_fast), ("alt", drop_alt)):
        for g in (0.10, 0.12, 0.14, 0.16, 0.18, 0.20):
            r = kit.evaluate(make_pred(rule, g), sl)
            print(f"{name} g={g}: f1 {r['f1']:.4f} one_tom {r['one_tom_f1']:.4f} kick {r['per_class']['kick']['f1']:.3f} (p{r['per_class']['kick']['p']:.3f} r{r['per_class']['kick']['r']:.3f})", flush=True)
