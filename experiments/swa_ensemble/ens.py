"""Probability-ensemble utilities (CPU only): uniform averages and per-class blend weights tuned honestly."""
import itertools, sys
sys.path.insert(0, "experiments")
import numpy as np
from scipy.ndimage import maximum_filter1d
from common import THRESH_GRID, decode_fast, score_events, full_report, tune_thresholds
from chartgen import config
from chartgen.events import match_count, prf
from chartgen.labels import N_CLASSES


def avg(members, w=None):
    """members: list of preds lists [(probs, ref)]; w: [M] or [M, C] weights. -> preds list."""
    M = len(members)
    w = np.ones(M) / M if w is None else np.asarray(w, np.float32)
    if w.ndim == 1:
        w = np.repeat(w[:, None], N_CLASSES, 1)
    out = []
    for i in range(len(members[0])):
        p = sum(members[m][i][0] * w[m][None, :] for m in range(M))
        out.append((p.astype(np.float32), members[0][i][1]))
    return out


def _col_counts(col, ref_t, grid):
    """(tp, ne, nr) per threshold for one class column of one song."""
    mx = maximum_filter1d(col, size=5, mode="constant")
    t = np.nonzero((col >= mx) & (col > 0.03))[0]
    p = col[t]
    tt = t / config.FPS
    out = np.zeros((len(grid), 3), np.int64)
    for j, th in enumerate(grid):
        e = tt[p >= th]
        out[j] = (match_count(e, ref_t), len(e), len(ref_t))
    return out


def weight_grid(M, step):
    n = int(round(1 / step))
    return [np.array(v) / n for v in itertools.product(range(n + 1), repeat=M) if sum(v) == n]


def tune_blend(members, idx, wgrid, grid=THRESH_GRID):
    """Per class: best (weights, threshold) on songs idx. Returns W [M,C], th [C]."""
    M = len(members)
    W = np.zeros((M, N_CLASSES), np.float32)
    th = np.zeros(N_CLASSES, np.float32)
    for c in range(N_CLASSES):
        best = (-1, None, None)
        for w in wgrid:
            tot = np.zeros((len(grid), 3), np.int64)
            for i in idx:
                ref = members[0][i][1]
                col = sum(w[m] * members[m][i][0][:, c] for m in range(M) if w[m] > 0)
                tot += _col_counts(col, ref.times[ref.pads == c], grid)
            f = [prf(*r)[2] for r in tot]
            j = int(np.argmax(f))
            if f[j] > best[0] + 1e-9:
                best = (f[j], w, grid[j])
        W[:, c], th[c] = best[1], best[2]
    return W, th


def blend_report(members, step=0.25):
    """Official (tune on all) and honest (2-fold) F1 for per-class tuned blend weights."""
    n = len(members[0])
    wg = weight_grid(len(members), step)
    allidx = list(range(n))
    W, th = tune_blend(members, allidx, wg)
    bl = avg(members, W)
    s = score_events([decode_fast(p, th) for p, _ in bl], [r for _, r in bl])
    halves = [allidx[0::2], allidx[1::2]]
    evs, refs = [], []
    for h in (0, 1):
        Wh, thh = tune_blend(members, halves[1 - h], wg)
        bh = avg(members, Wh)
        for i in halves[h]:
            evs.append(decode_fast(bh[i][0], thh)); refs.append(bh[i][1])
    hs = score_events(evs, refs)
    return {"f1": s["f1"], "honest_f1": hs["f1"], "per_class": s["per_class"], "W": W.tolist(),
            "thresholds": th.tolist(), "kick_speed_per_100": s["kick_speed_per_100"]}
