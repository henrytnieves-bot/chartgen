"""Error breakdown per class: timing misses vs tom/cym swaps vs lane confusions vs threshold misses."""
import sys, json; sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/decoding")
import numpy as np
from common import Corpus, load_val_probs, tune_thresholds, decode_fast, logger, exp_dir
from chartgen.events import candidates
from chartgen.labels import CLASS_NAMES, PAD_LANE, Pad
import decoder as D

def match_idx(e, r, tol=0.05):
    i = j = 0; me = np.zeros(len(e), bool); mr = np.zeros(len(r), bool)
    while i < len(e) and j < len(r):
        d = e[i] - r[j]
        if abs(d) <= tol: me[i] = mr[j] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return me, mr

def near(x, ys, lo, hi):
    if len(ys) == 0: return np.zeros(len(x), bool)
    k = np.searchsorted(ys, x)
    d = np.full(len(x), np.inf)
    for kk in (k - 1, k):
        ok = (kk >= 0) & (kk < len(ys))
        d[ok] = np.minimum(d[ok], np.abs(ys[np.clip(kk, 0, len(ys)-1)][ok] - x[ok]))
    return (d > lo) & (d <= hi)

def analyse(P, params, log):
    lane = np.array([PAD_LANE[Pad(c)] for c in range(8)])
    fp = {n: dict(n=0, type_swap=0, other_lane=0, timing=0, spurious=0) for n in CLASS_NAMES}
    fn = {n: dict(n=0, type_swap=0, other_lane=0, timing=0, below_th=0, nothing=0) for n in CLASS_NAMES}
    offs = {n: [] for n in CLASS_NAMES}
    for probs, ref in P:
        ev = D.decode(probs, params)
        src = D._sources(probs)[0]
        cand = candidates(src)
        for c, n in enumerate(CLASS_NAMES):
            e = np.sort(ev.times[ev.pads == c]); r = np.sort(ref.times[ref.pads == c])
            me, mr = match_idx(e, r)
            # offsets of matched pairs
            if len(e) and len(r):
                k = np.clip(np.searchsorted(r, e[me]), 0, len(r)-1); k2 = np.clip(k-1, 0, len(r)-1)
                dd = np.where(np.abs(r[k]-e[me]) < np.abs(r[k2]-e[me]), e[me]-r[k], e[me]-r[k2]); offs[n] += list(dd)
            same_lane_other = np.sort(ref.times[(lane[ref.pads] == lane[c]) & (ref.pads != c)])
            other_lane = np.sort(ref.times[lane[ref.pads] != lane[c]])
            x = e[~me]; fp[n]["n"] += len(x)
            a = near(x, same_lane_other, -1, 0.05); b = near(x, other_lane, -1, 0.05) & ~a
            tm = near(x, r, 0.05, 0.1) & ~a & ~b
            fp[n]["type_swap"] += int(a.sum()); fp[n]["other_lane"] += int(b.sum()); fp[n]["timing"] += int(tm.sum())
            fp[n]["spurious"] += int((~a & ~b & ~tm).sum())
            ests_sl = np.sort(ev.times[(lane[ev.pads] == lane[c]) & (ev.pads != c)])
            ests_ol = np.sort(ev.times[lane[ev.pads] != lane[c]])
            ct = np.nonzero(cand[:, c])[0] / 100.0
            y = r[~mr]; fn[n]["n"] += len(y)
            a = near(y, ests_sl, -1, 0.05); tm = near(y, e, 0.05, 0.1) & ~a
            bt = near(y, ct, -1, 0.05) & ~a & ~tm; b = near(y, ests_ol, -1, 0.05) & ~a & ~tm & ~bt
            fn[n]["type_swap"] += int(a.sum()); fn[n]["timing"] += int(tm.sum()); fn[n]["below_th"] += int(bt.sum())
            fn[n]["other_lane"] += int(b.sum()); fn[n]["nothing"] += int((~a & ~tm & ~bt & ~b).sum())
    log("FP breakdown (type_swap = ref of other type on same lane within 50ms; other_lane = ref on another lane within 50ms; timing = own-class ref 50-100ms away)")
    for n in CLASS_NAMES: log(f"  FP {n:6s} {fp[n]}")
    log("FN breakdown (type_swap = est of other type same lane; below_th = own-class peak <50ms but under threshold; other_lane = only an other-lane est nearby)")
    for n in CLASS_NAMES: log(f"  FN {n:6s} {fn[n]}")
    for n in CLASS_NAMES:
        o = np.array(offs[n]) * 1000
        if len(o): log(f"  offset {n:6s} mean {o.mean():+.1f}ms median {np.median(o):+.1f}ms |o|>30ms {np.mean(np.abs(o)>30):.3f}")
    return fp, fn

if __name__ == "__main__":
    log = logger("decoding")
    c = Corpus()
    P = load_val_probs("base_sft", c)
    th = tune_thresholds(P)
    import copy
    prm = copy.deepcopy(D.DEFAULT_PARAMS)
    for u, cls in D.UNITS.items(): prm["units"][u]["th"] = [float(th[k]) for k in cls]
    log("=== confusion analysis: base_sft, harness-tuned thresholds")
    fp, fn = analyse(P, prm, log)
    json.dump({"fp": fp, "fn": fn}, open(exp_dir("decoding") / "confusion_base_sft.json", "w"), indent=1)
