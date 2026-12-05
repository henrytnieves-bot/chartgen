"""Reusable decoder + tuner for pro-drums frame probabilities (experiment "decoding").

decode(probs, params) -> chartgen.events.Events
    probs: [T, 8] array, or a list of [T, 8] arrays (sources to blend, e.g. [sft, adtof_init]).
    params: dict (see DEFAULT_PARAMS); json-serialisable.

tune(preds, space=None, objective="micro") -> params
    preds: list of (probs_or_list, ref Events) — tuned on exactly these songs.

honest(preds, space=None, ...) -> score dict
    2-fold cross-tuned evaluation (same even/odd halves as common.honest_score).

Decoding pipeline, per "unit" (kick, snare, and the three tom/cymbal lanes Y, B, G):
  1. blend sources with per-unit weights            probs = sum_s w[s] * src[s]
  2. optional gaussian smoothing over time (global sigma)
  3. peak picking (local max within +-radius frames, > floor), as chartgen.events.candidates
  4. lane units: either "indep" (tom and cymbal peak-picked separately, as the baseline) or
     joint: lane prob = max/sum(tom, cym), one peak list for the lane, and each peak becomes
     a cymbal if p_cym / (p_tom + p_cym) > bias else a tom (no same-lane tom+cym clashes).
  5. min-gap NMS per class: a peak within `gap` s of a stronger kept peak of the same class
     is dropped (kills kick double-hits). NMS is threshold-independent for kept peaks.
  6. per-class thresholds, then chartgen.events.resolve_conflicts (<=2 hands, 1 gem/lane).

The tuner picks, per unit, the option (blend, mode, bias, gap, thresholds) maximising the
global micro F1 = 2 sum(tp) / (sum(n_est) + sum(n_ref)) via Dinkelbach iterations — not
per-class F1 like the harness (per-class optimum over-predicts on weak classes).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numba
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from chartgen import config
from chartgen.events import Events, class_counts, prf, resolve_conflicts
from chartgen.labels import N_CLASSES

FPS = config.FPS
TOL = 0.05
UNITS = {"kick": (0,), "snare": (1,), "y": (2, 3), "b": (4, 5), "g": (6, 7)}  # lane units: (tom, cym)
GRID = np.round(np.arange(0.06, 0.951, 0.02), 2)

DEFAULT_PARAMS = {
    "smooth": 0.0, "radius": 2, "floor": 0.03,
    "units": {
        "kick": {"w": [1.0], "gap": 0.0, "th": [0.5]},
        "snare": {"w": [1.0], "gap": 0.0, "th": [0.5]},
        "y": {"w": [1.0], "mode": "indep", "bias": 0.5, "gap": 0.0, "th": [0.5, 0.5]},
        "b": {"w": [1.0], "mode": "indep", "bias": 0.5, "gap": 0.0, "th": [0.5, 0.5]},
        "g": {"w": [1.0], "mode": "indep", "bias": 0.5, "gap": 0.0, "th": [0.5, 0.5]},
    },
}

DEFAULT_SPACE = {
    "w": [[1.0]],                       # list of blend-weight vectors (one weight per source)
    "gap_kick": [0.0, 0.05, 0.06, 0.07, 0.08, 0.09],
    "gap_hand": [0.0, 0.04, 0.06],
    "modes": ["indep", "max", "sum"],
    "bias": [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7],
    "grid": GRID,
}


# ---------------------------------------------------------------- numba kernels
@numba.njit(cache=True)
def _match(est, ref, tol):
    i = j = n = 0
    while i < len(est) and j < len(ref):
        d = est[i] - ref[j]
        if abs(d) <= tol:
            n += 1
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return n


@numba.njit(cache=True)
def _sweep(t, p, eoff, r, roff, grid, tol):
    """t,p: concatenated per-song sorted candidate times/probs (eoff offsets); r: refs (roff).
    Returns tp[g], ne[g] summed over songs."""
    G = len(grid)
    tp = np.zeros(G, np.int64)
    ne = np.zeros(G, np.int64)
    for s in range(len(eoff) - 1):
        ts, ps = t[eoff[s]:eoff[s + 1]], p[eoff[s]:eoff[s + 1]]
        rs = r[roff[s]:roff[s + 1]]
        for g in range(G):
            est = ts[ps >= grid[g]]
            ne[g] += len(est)
            tp[g] += _match(est, rs, tol)
    return tp, ne


@numba.njit(cache=True)
def _nms(t, p, gap):
    """t sorted. Greedy by descending p: drop peaks within gap of a stronger kept peak."""
    n = len(t)
    keep = np.ones(n, np.bool_)
    if gap <= 0 or n < 2:
        return keep
    order = np.argsort(-p, kind="mergesort")
    alive = np.zeros(n, np.bool_)
    for k in range(n):
        i = order[k]
        ok = True
        j = i - 1
        while j >= 0 and t[i] - t[j] < gap - 1e-9:
            if alive[j]:
                ok = False
                break
            j -= 1
        if ok:
            j = i + 1
            while j < n and t[j] - t[i] < gap - 1e-9:
                if alive[j]:
                    ok = False
                    break
                j += 1
        if ok:
            alive[i] = True
        else:
            keep[i] = False
    return keep


# ---------------------------------------------------------------- candidate generation
def _sources(probs):
    return [np.asarray(probs, np.float32)] if not isinstance(probs, (list, tuple)) else [np.asarray(x, np.float32) for x in probs]


def _blend(srcs, w, cols):
    w = list(w) + [0.0] * (len(srcs) - len(w))
    out = None
    for s, ws in zip(srcs, w):
        if ws == 0:
            continue
        x = ws * s[:, cols]
        out = x if out is None else out + x
    return out


def _peaks(x, radius, floor):
    """x [T] -> frame indices of local maxima (same rule as chartgen.events.candidates)."""
    mx = maximum_filter1d(x, size=2 * radius + 1, mode="constant")
    return np.nonzero((x >= mx) & (x > floor))[0]


def unit_candidates(srcs, unit, cfg, g):
    """Return {class: (times_s sorted, probs)} for one unit under config cfg and global opts g."""
    cols = list(UNITS[unit])
    x = _blend(srcs, cfg["w"], cols)
    if g.get("smooth", 0) > 0:
        x = gaussian_filter1d(x, g["smooth"], axis=0, mode="constant")
    R, fl = int(g.get("radius", 2)), float(g.get("floor", 0.03))
    out = {}
    mode = cfg.get("mode", "indep") if len(cols) == 2 else "indep"
    if mode == "indep":
        for k, c in enumerate(cols):
            f = _peaks(x[:, k], R, fl)
            t, p = f / FPS, x[f, k]
            keep = _nms(t, p, float(cfg.get("gap", 0.0)))
            out[c] = (t[keep], p[keep])
        return out
    tom, cym = x[:, 0], x[:, 1]
    lane = np.maximum(tom, cym) if mode == "max" else np.minimum(tom + cym, 1.0)
    f = _peaks(lane, R, fl)
    t, p = f / FPS, lane[f]
    keep = _nms(t, p, float(cfg.get("gap", 0.0)))
    f, t, p = f[keep], t[keep], p[keep]
    # type decision from the +-1 frame max of each class around the peak
    T = len(lane)
    tm = maximum_filter1d(tom, 3, mode="constant")[f]
    cm = maximum_filter1d(cym, 3, mode="constant")[f]
    is_cym = cm / np.maximum(tm + cm, 1e-6) > float(cfg.get("bias", 0.5))
    out[cols[0]] = (t[~is_cym], p[~is_cym])
    out[cols[1]] = (t[is_cym], p[is_cym])
    return out


def decode(probs, params=None, resolve=True) -> Events:
    params = params or DEFAULT_PARAMS
    srcs = _sources(probs)
    ts, cs, ps = [], [], []
    for unit, cfg in params["units"].items():
        cands = unit_candidates(srcs, unit, cfg, params)
        for k, c in enumerate(UNITS[unit]):
            t, p = cands[c]
            sel = p >= cfg["th"][k]
            ts.append(t[sel]); ps.append(p[sel]); cs.append(np.full(int(sel.sum()), c, np.int8))
    ev = Events(np.concatenate(ts), np.concatenate(cs), np.concatenate(ps).astype(np.float32)).sorted()
    return resolve_conflicts(ev) if resolve else ev


# ---------------------------------------------------------------- tuning
def _unit_configs(unit, space):
    lane = len(UNITS[unit]) == 2
    gaps = space["gap_kick"] if unit == "kick" else space["gap_hand"]
    for w in space["w"]:
        for gap in gaps:
            if not lane:
                yield {"w": list(w), "gap": gap}
                continue
            for mode in space["modes"]:
                for bias in ([0.5] if mode == "indep" else space["bias"]):
                    yield {"w": list(w), "mode": mode, "bias": bias, "gap": gap}


def _tables(preds, unit, cfg, g, grid):
    """tp/ne tables [n_cls, G] for one unit config over songs."""
    per = {c: ([], []) for c in UNITS[unit]}
    refs = {c: [] for c in UNITS[unit]}
    for probs, ref in preds:
        cands = unit_candidates(_sources(probs), unit, cfg, g)
        for c in UNITS[unit]:
            per[c][0].append(cands[c][0]); per[c][1].append(cands[c][1])
            refs[c].append(np.sort(ref.times[ref.pads == c]))
    tps, nes = [], []
    for c in UNITS[unit]:
        eoff = np.cumsum([0] + [len(a) for a in per[c][0]])
        roff = np.cumsum([0] + [len(a) for a in refs[c]])
        tp, ne = _sweep(np.concatenate(per[c][0]).astype(np.float64), np.concatenate(per[c][1]).astype(np.float64),
                        eoff, np.concatenate(refs[c]).astype(np.float64), roff, grid.astype(np.float64), TOL)
        tps.append(tp); nes.append(ne)
    return np.array(tps), np.array(nes)


def build_tables(preds, space=None, g=None):
    """Precompute, per unit, a list of (cfg, tp[n_cls,G], ne[n_cls,G]) and per-class n_ref."""
    space = {**DEFAULT_SPACE, **(space or {})}
    g = {"smooth": 0.0, "radius": 2, "floor": 0.03, **(g or {})}
    grid = np.asarray(space["grid"])
    nref = np.zeros(N_CLASSES, np.int64)
    for _, ref in preds:
        nref += np.bincount(ref.pads.astype(int), minlength=N_CLASSES)
    tabs = {u: [(cfg, *_tables(preds, u, cfg, g, grid)) for cfg in _unit_configs(u, space)] for u in UNITS}
    return {"tabs": tabs, "nref": nref, "grid": grid, "g": g}


def _unit_options(u, entries, grid):
    """Flatten a unit's (cfg, thresholds) options into arrays tp, ne + a decoder for the index."""
    TP, NE, IDX = [], [], []
    G = len(grid)
    for ci, (cfg, tp, ne) in enumerate(entries):
        if tp.shape[0] == 1:
            TP.append(tp[0]); NE.append(ne[0]); IDX += [(ci, (a,)) for a in range(G)]
        else:
            TP.append((tp[0][:, None] + tp[1][None, :]).ravel()); NE.append((ne[0][:, None] + ne[1][None, :]).ravel())
            IDX += [(ci, (a, b)) for a in range(G) for b in range(G)]
    return np.concatenate(TP), np.concatenate(NE), IDX


def select(tables, objective="micro", restrict=None):
    """Pick per-unit options maximising micro F1 (Dinkelbach) or per-class F1 (harness-like).
    restrict: optional fn(unit, cfg) -> bool to limit the configs considered."""
    grid, nref = tables["grid"], tables["nref"]
    NR = int(nref.sum())
    opts = {}
    for u, entries in tables["tabs"].items():
        ents = [e for e in entries if restrict is None or restrict(u, e[0])]
        opts[u] = (ents, *_unit_options(u, ents, grid))
    choice = {}
    if objective == "micro":
        lam = 0.8
        for _ in range(30):
            TPs = NEs = 0
            for u, (ents, tp, ne, idx) in opts.items():
                k = int(np.argmax(2 * tp - lam * ne))
                choice[u] = k
                TPs += tp[k]; NEs += ne[k]
            new = 2 * TPs / (NEs + NR)
            if abs(new - lam) < 1e-12:
                break
            lam = new
    elif objective == "class":  # exact harness protocol: each class's own F1 (first config only)
        G = len(grid)
        for u, (ents, tp, ne, idx) in opts.items():
            _, tpe, nee = ents[0]
            best = [int(np.argmax(2 * tpe[k] / np.maximum(nee[k] + nref[c], 1))) for k, c in enumerate(UNITS[u])]
            choice[u] = best[0] if len(best) == 1 else best[0] * G + best[1]
    else:  # per-unit F1 (for lane units: micro over the unit's two classes)
        for u, (ents, tp, ne, idx) in opts.items():
            nr = sum(int(nref[c]) for c in UNITS[u])
            choice[u] = int(np.argmax(2 * tp / np.maximum(ne + nr, 1)))
    params = {**tables["g"], "units": {}}
    tot = np.zeros(2)
    for u, (ents, tp, ne, idx) in opts.items():
        k = choice[u]
        ci, ths = idx[k]
        cfg = dict(ents[ci][0])
        cfg["th"] = [float(grid[a]) for a in ths]
        params["units"][u] = cfg
        tot += (tp[k], ne[k])
    params["tune_f1"] = float(2 * tot[0] / (tot[1] + NR))
    return params


def tune(preds, space=None, objective="micro", g_space=None, restrict=None):
    """Tune decoder params on preds. g_space: list of global option dicts (smooth/radius/floor)
    to try; the one with the best tuned micro F1 on preds is kept."""
    best = None
    for g in (g_space or [{}]):
        p = select(build_tables(preds, space, g), objective, restrict)
        if best is None or p["tune_f1"] > best["tune_f1"]:
            best = p
    return best


# ---------------------------------------------------------------- evaluation
def score(preds, params) -> dict:
    from common import score_events
    return score_events([decode(p, params) for p, _ in preds], [r for _, r in preds])


def honest(preds, space=None, objective="micro", g_space=None, restrict=None, return_params=False):
    """2-fold cross-tuned: tune on even songs -> decode odd songs, and vice versa."""
    from common import score_events
    halves = [preds[0::2], preds[1::2]]
    evs, refs, ps = [], [], []
    for i in (0, 1):
        prm = tune(halves[1 - i], space, objective, g_space, restrict)
        ps.append(prm)
        for p, r in halves[i]:
            evs.append(decode(p, prm)); refs.append(r)
    out = score_events(evs, refs)
    return (out, ps) if return_params else out


def report(preds, space=None, objective="micro", g_space=None, restrict=None) -> dict:
    """Official-style (tuned on all val songs) + honest numbers, like common.full_report."""
    prm = tune(preds, space, objective, g_space, restrict)
    s = score(preds, prm)
    h, hp = honest(preds, space, objective, g_space, restrict, return_params=True)
    return {"f1": s["f1"], "honest_f1": h["f1"], "lane_f1": s["lane_f1"], "per_class": s["per_class"],
            "honest_per_class": h["per_class"], "violations_per_100": s["violations_per_100"],
            "kick_speed_per_100": s["kick_speed_per_100"], "params": prm, "honest_params": hp}


def save_params(params, path):
    Path(path).write_text(json.dumps(params, indent=2, default=float))


def load_params(path):
    return json.loads(Path(path).read_text())
