"""Probe: cross-activation relabel. CY hit with high HH act -> y_cym; HH hit with high CY act -> ride(b)/crash(g) by the base ride test."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import HH, CY, Pad
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
S = kit.songs(split)
def mk(x_hh_to_y, y_cy_to_bg, ridecnt=4):
    def p(song):
        hits = base.detect(song); act = song.act
        cy, hh = hits[CY][0], hits[HH][0]; out = []
        a = lambda t, k: act[max(int(round(t * 100)) - 1, 0):int(round(t * 100)) + 2, k].max()
        for t, s in zip(*hits[HH]):
            if y_cy_to_bg is not None and a(t, CY) >= y_cy_to_bg:
                ride = np.sum(np.abs(cy - t) <= 1) >= ridecnt
                out.append((t, int(Pad.B_CYM if ride else Pad.G_CYM), s))
            else: out.append((t, int(Pad.Y_CYM), s))
        for t, s in zip(*hits[CY]):
            if x_hh_to_y is not None and a(t, HH) >= x_hh_to_y: out.append((t, int(Pad.Y_CYM), s)); continue
            ride = np.sum(np.abs(cy - t) <= 1) >= 4 and np.sum(np.abs(hh - t) <= 1) <= 1
            out.append((t, int(Pad.B_CYM if ride else Pad.G_CYM), s))
        return base.post(song, base.kick_snare(song, hits) + base.toms(song, hits) + out)
    return p
for name, args in [("base", (None, None)), ("CY->y if aHH>=.3", (.3, None)), ("CY->y if aHH>=.5", (.5, None)), ("CY->y if aHH>=.7", (.7, None)),
                   ("HH->bg if aCY>=.3", (None, .3)), ("HH->bg if aCY>=.5", (None, .5)), ("HH->bg if aCY>=.7", (None, .7)), ("both .5/.5", (.5, .5))]:
    r = kit.evaluate(mk(*args), S); pc = r["per_class"]
    print(f"{name:22s} f1 {r['f1']:.4f} 1tom {r['one_tom_f1']:.4f} y {pc['y_cym']['f1']:.3f} b {pc['b_cym']['f1']:.3f} g {pc['g_cym']['f1']:.3f}", flush=True)
