"""ANALYSIS: can a high-band spectral-flux onset detector recover the ~25% of ref cymbal notes ADTOF HH/CY misses?
Reports, for flux peaks (top-quantile thresholds) that are NOT within 50 ms of an ADTOF HH/CY peak: precision vs ref cymbal notes (any lane), and how many missed ref notes they recover."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import HH, CY
def has(x, t, w=.05):
    if not len(x) or not len(t): return np.zeros(len(t), bool)
    i = np.clip(np.searchsorted(x, t), 1, max(len(x) - 1, 1)); lo = x[np.clip(i - 1, 0, len(x) - 1)]; hi = x[np.clip(i, 0, len(x) - 1)]
    return np.minimum(abs(lo - t), abs(hi - t)) <= w
res = {q: np.zeros(4) for q in (0.5, 1.0, 2.0, 3.0)}  # new peaks, new peaks that are TP, missed refs, recovered
with kit.cpu_slots(1):
    for s in kit.songs("tune_small"):
        a = s.blind(); ref = s.ref; h = base.detect(a)
        rt = np.sort(ref.times[np.isin(ref.pads, [3, 5, 7])]); other = np.sort(ref.times[~np.isin(ref.pads, [3, 5, 7])])
        F = a.feats; hf = F[:, 56:]
        flux = np.maximum(hf[1:] - hf[:-1], 0).sum(1); flux = np.r_[0, flux]
        flux = flux / (np.median(flux[flux > 0]) + 1e-6) if (flux > 0).any() else flux
        pk = np.sort(np.concatenate([h[HH][0], h[CY][0]]))
        miss = ~has(pk, rt)
        for q in res:
            t = kit.peaks(np.clip(flux / 20, 0, 1), q / 20 * 1.0, pre_avg=10, post_avg=1)
            new = t[~has(pk, t)]
            tp = has(rt, new); res[q] += [len(new), tp.sum(), miss.sum(), has(new, rt[miss]).sum()]
        s.free()
for q, v in res.items(): print(f"flux peak thr {q}: new peaks {int(v[0])} precision(vs ref cym) {v[1]/max(v[0],1):.3f} ; recovered {int(v[3])}/{int(v[2])} missed refs = {v[3]/v[2]:.3f}")
