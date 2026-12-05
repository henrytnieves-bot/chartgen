"""ANALYSIS: HH/CY coincidence and what the chart does; ref lane co-occurrence; per-song lane usage stats."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import HH, CY
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
def has(x, t, w=.05):
    if not len(x): return np.zeros(len(t), bool)
    i = np.clip(np.searchsorted(x, t), 1, max(len(x) - 1, 1)); 
    return np.minimum(np.abs(x[np.clip(i-1,0,len(x)-1)] - t), np.abs(x[np.clip(i,0,len(x)-1)] - t)) <= w
co = {k: 0 for k in "n_ref_bg n_ref_bg_with_y n_ref_y n_y_with_bg n_cy_hits n_cy_with_hh cy_hh_refY_only cy_hh_ref_bg_only cy_hh_both cy_hh_none n_ref_b n_ref_g".split()}
nb_songs = {"ride_song(b>=20% of cym)": 0, "no_b": 0, "no_g": 0, "no_y": 0, "n": 0, "b>y": 0}
pairs_pat = np.zeros((2, 2), int)
with kit.cpu_slots(1):
    for s in kit.songs(split):
        a = s.blind(); ref = s.ref; h = base.detect(a)
        ty, tb, tg = (np.sort(ref.times[ref.pads == p]) for p in (3, 5, 7)); tbg = np.sort(np.r_[tb, tg])
        co["n_ref_bg"] += len(tbg); co["n_ref_bg_with_y"] += has(ty, tbg).sum(); co["n_ref_y"] += len(ty); co["n_y_with_bg"] += has(tbg, ty).sum()
        co["n_ref_b"] += len(tb); co["n_ref_g"] += len(tg)
        hh, cy = h[HH][0], h[CY][0]
        both = has(hh, cy); co["n_cy_hits"] += len(cy); co["n_cy_with_hh"] += both.sum()
        c = cy[both]
        if len(c):
            ry, rbg = has(ty, c), has(tbg, c)
            co["cy_hh_refY_only"] += (ry & ~rbg).sum(); co["cy_hh_ref_bg_only"] += (~ry & rbg).sum(); co["cy_hh_both"] += (ry & rbg).sum(); co["cy_hh_none"] += (~ry & ~rbg).sum()
        tot = len(ty) + len(tb) + len(tg)
        if tot > 50:
            nb_songs["n"] += 1; nb_songs["ride_song(b>=20% of cym)"] += len(tb) >= .2 * tot; nb_songs["no_b"] += len(tb) < .02 * tot; nb_songs["no_g"] += len(tg) < .02 * tot; nb_songs["no_y"] += len(ty) < .02 * tot; nb_songs["b>y"] += len(tb) > len(ty)
        s.free()
print(co)
print("ref b/g notes that have simultaneous y_cym: %.3f ; ref y notes with simultaneous b/g: %.3f" % (co["n_ref_bg_with_y"] / co["n_ref_bg"], co["n_y_with_bg"] / co["n_ref_y"]))
print("CY hits with HH peak within 50 ms: %.3f ; there the ref has: y only %.3f, b/g only %.3f, both %.3f, nothing %.3f" % tuple([co["n_cy_with_hh"] / co["n_cy_hits"]] + [co[k] / co["n_cy_with_hh"] for k in ("cy_hh_refY_only", "cy_hh_ref_bg_only", "cy_hh_both", "cy_hh_none")]))
print(nb_songs)
