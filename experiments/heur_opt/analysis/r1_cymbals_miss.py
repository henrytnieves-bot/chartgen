"""ANALYSIS: why are ref cymbal notes missed (no HH/CY peak within 50 ms)? timing offsets, IOI, per-song concentration, sustained activation at the ref time."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import HH, CY
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
off = []; ioi_all = []; ioi_miss = []; act_miss = []; act_hit = []; per_song = []; near100 = 0; nmiss = 0; ntot = 0
dens_rows = []
with kit.cpu_slots(1):
    for s in kit.songs(split):
        a = s.blind(); ref = s.ref; h = base.detect(a)
        rm = np.isin(ref.pads, [3, 5, 7]); rt = np.sort(ref.times[rm])
        if len(rt) < 5: s.free(); continue
        pk = np.sort(np.concatenate([h[HH][0], h[CY][0]]))
        if not len(pk): s.free(); continue
        k = np.clip(np.searchsorted(pk, rt), 1, len(pk) - 1) if len(pk) > 1 else np.zeros(len(rt), int)
        cand = np.stack([pk[np.clip(k - 1, 0, len(pk) - 1)], pk[k]]);
        d = cand - rt; j = np.argmin(np.abs(d), 0); dd = d[j, np.arange(len(rt))]
        miss = np.abs(dd) > 0.05
        ioi = np.r_[9, np.diff(rt)]
        ioi_all.append(ioi); ioi_miss.append(ioi[miss])
        off.append(dd[~miss])
        near100 += int(np.sum(miss & (np.abs(dd) <= 0.10))); nmiss += int(miss.sum()); ntot += len(rt)
        fr = np.clip(np.round(rt * 100).astype(int), 0, len(a.act) - 1)
        mx = np.maximum(a.act[fr, HH], a.act[fr, CY])
        act_miss.append(mx[miss]); act_hit.append(mx[~miss])
        per_song.append(miss.mean())
        s.free()
off = np.concatenate(off); ioi_all = np.concatenate(ioi_all); ioi_miss = np.concatenate(ioi_miss)
am = np.concatenate(act_miss); ah = np.concatenate(act_hit)
print("ref cym notes", ntot, "missed", nmiss, round(nmiss / ntot, 3), "; of missed, a peak exists within 50-100ms:", round(near100 / nmiss, 3))
print("signed offset of matched peaks (est-ref) ms: mean %.1f median %.1f p10 %.1f p90 %.1f" % tuple(1000 * x for x in (off.mean(), np.median(off), *np.quantile(off, [.1, .9]))))
for lo, hi in ((0, .13), (.13, .2), (.2, .3), (.3, .6), (.6, 10)):
    ma = (ioi_all >= lo) & (ioi_all < hi); mm = (ioi_miss >= lo) & (ioi_miss < hi)
    print(f"prev-ref-cym IOI [{lo},{hi}) share of notes {ma.mean():.3f}  miss rate {mm.sum() / ma.sum():.3f}")
print("act max(HH,CY) at ref time: missed median %.3f  hit median %.3f ; missed with act<0.05: %.2f" % (np.median(am), np.median(ah), (am < .05).mean()))
ps = np.array(per_song); print("per-song miss rate quantiles 10/50/90:", np.round(np.quantile(ps, [.1, .5, .9]), 2), "share of songs with miss>50%:", round((ps > .5).mean(), 3))
