"""Confusion matrix between unmatched estimates (FP) and unmatched refs (FN) within 50 ms."""
import sys, json, copy; sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/decoding")
import numpy as np
from common import Corpus, load_val_probs, tune_thresholds, logger, exp_dir
from chartgen.labels import CLASS_NAMES
import decoder as D
from confusion import match_idx

def confusion(P, params, log, tag):
    M = np.zeros((8, 9), int)   # rows: FP est class; cols: unmatched ref class it sits on, col 8 = none
    fp_kind = {n: dict(double_hit=0, timing_far=0, spurious=0) for n in CLASS_NAMES}
    fn_cls = np.zeros((8, 9), int)  # rows: FN ref class; cols: FP est class nearby, 8 = no FP nearby
    for probs, ref in P:
        ev = D.decode(probs, params)
        fps, fns = [], []
        for c in range(8):
            e = np.sort(ev.times[ev.pads == c]); r = np.sort(ref.times[ref.pads == c])
            me, mr = match_idx(e, r)
            fps += [(t, c) for t in e[~me]]; fns += [(t, c) for t in r[~mr]]
            for t in e[~me]:
                d = np.abs(r - t) if len(r) else np.array([np.inf])
                de = np.abs(e - t); de = de[de > 0]
                fp_kind[CLASS_NAMES[c]]["double_hit" if len(de) and de.min() < 0.1 else ("timing_far" if d.min() <= 0.1 else "spurious")] += 0
        fn_t = np.array([t for t, _ in fns]); fn_c = np.array([c for _, c in fns])
        fp_t = np.array([t for t, _ in fps]); fp_c = np.array([c for _, c in fps])
        used = np.zeros(len(fns), bool)
        for t, c in sorted(fps, key=lambda x: x[0]):
            k = np.nonzero((np.abs(fn_t - t) <= 0.05) & ~used & (fn_c != c))[0] if len(fn_t) else []
            if len(k):
                j = k[np.argmin(np.abs(fn_t[k] - t))]; used[j] = True; M[c, fn_c[j]] += 1
            else:
                M[c, 8] += 1
        for j in np.nonzero(~used)[0]:
            fn_cls[fn_c[j], 8] += 1
        for j in np.nonzero(used)[0]:
            pass
    names = CLASS_NAMES + ["none"]
    log(f"=== {tag}: FP (rows=est class) paired with an unmatched ref of another class within 50 ms (cols); none = no such ref")
    log("        " + " ".join(f"{n:>6s}" for n in names))
    for c in range(8):
        log(f"  {CLASS_NAMES[c]:6s}" + " ".join(f"{v:6d}" for v in M[c]))
    tot_fp = M.sum(); swaps = M[:, :8].sum()
    log(f"  total FP {tot_fp}: class confusions {swaps} ({swaps/tot_fp:.1%}), unpaired FP {M[:,8].sum()}; total unpaired FN {fn_cls[:,8].sum()} (pure misses)")
    lane = np.array([0, 1, 2, 2, 3, 3, 4, 4]); cym = np.array([0, 0, 0, 1, 0, 1, 0, 1])
    sl = sum(M[a, b] for a in range(8) for b in range(8) if lane[a] == lane[b] and a != b)
    cc = sum(M[a, b] for a in range(8) for b in range(8) if lane[a] != lane[b] and cym[a] and cym[b])
    tt = sum(M[a, b] for a in range(8) for b in range(8) if lane[a] != lane[b] and a in (1,2,4,6) and b in (1,2,4,6))
    log(f"  same-lane tom<->cym swaps {sl}; cymbal colour swaps {cc}; tom/snare colour swaps {tt}; other {swaps-sl-cc-tt}")
    return M

def kick_doubles(P, params, log):
    n = dh = dh_fp = 0
    for probs, ref in P:
        ev = D.decode(probs, params); e = np.sort(ev.times[ev.pads == 0]); r = np.sort(ref.times[ref.pads == 0])
        me, _ = match_idx(e, r); d = np.diff(e); idx = np.nonzero((d < 0.07))[0]
        dh += len(idx); dh_fp += int(sum((not me[i]) or (not me[i + 1]) for i in idx)); n += len(ev)
    log(f"  kick pairs <70ms: {dh} ({100*dh/n:.2f}/100 notes), of which involve an FP: {dh_fp}")

if __name__ == "__main__":
    log = logger("decoding"); c = Corpus()
    for src in ["base_sft", "base_adtof_init"]:
        P = load_val_probs(src, c); th = tune_thresholds(P)
        prm = copy.deepcopy(D.DEFAULT_PARAMS)
        for u, cls in D.UNITS.items(): prm["units"][u]["th"] = [float(th[k]) for k in cls]
        M = confusion(P, prm, log, src + " harness thresholds")
        kick_doubles(P, prm, log)
        np.save(exp_dir("decoding") / f"confusion_{src}.npy", M)
