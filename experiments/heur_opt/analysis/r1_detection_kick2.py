"""Kick double-bass run-thinning prototypes (audio-only rules). usage: r1_detection_kick2.py <split> [n]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, kit
from r1_detection_kick import make_pred

def runs(t, g):
    r, cur = [], [0]
    for i in range(1, len(t)):
        if t[i] - t[i - 1] < g: cur.append(i)
        else: r.append(cur); cur = [i]
    r.append(cur); return r

def thin(phase, minlen, g):
    def rule(t, s, _g):
        keep = np.ones(len(t), bool)
        for r in runs(t, g):
            if len(r) < minlen: continue
            r = np.array(r); a, b = r[0::2], r[1::2]
            if phase == "first": drop = b
            elif phase == "strong": drop = b if s[a].sum() >= s[b].sum() else a
            elif phase == "weak": drop = b if s[a].sum() <= s[b].sum() else a   # control
            keep[drop] = False
        return keep
    return rule

if __name__ == "__main__":
    sl = kit.songs(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
    for phase in ("first", "strong"):
        for minlen in (3, 4, 6):
            for g in (0.13, 0.15, 0.17):
                r = kit.evaluate(make_pred(thin(phase, minlen, g), g), sl); k = r["per_class"]["kick"]
                print(f"{phase} minlen={minlen} g={g}: f1 {r['f1']:.4f} one_tom {r['one_tom_f1']:.4f} kick {k['f1']:.3f} p{k['p']:.3f} r{k['r']:.3f}", flush=True)
