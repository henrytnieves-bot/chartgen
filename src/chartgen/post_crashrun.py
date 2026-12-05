"""Two-level ("hysteresis") crash cut-off: a g_cym peak below the checkpoint's crash threshold but above a lower bar is charted
as a crash when confident crashes nearby support it.

Stage of the post-processing chain (see post.py):  apply(notes, ctx) -> notes.  Pure and deterministic.

Support forms (a candidate is accepted when ANY rule of PARAMS["rules"] holds; a rule is a set of forms that must ALL hold, plus its own
lower bar `lo` on p_g):
  prox     a charted crash within `w` seconds before or after
  lattice  periodicity: two consecutive charted crashes a < b with gap g in [pmin, pmax] define the lattice b + k*g (k = 1..kmax) and
           a - k*g; the candidate lies on it within tol_abs + tol_rel * k * g seconds
  kind     same accompaniment: the nearest charted crash within `kind_w` seconds has the same (snare charted?, kick charted?) as the
           candidate's hit
  bare     nothing else is charted on the candidate's hit (no snare, kick, tom, hi-hat or ride within 60 ms)
  nohat    no hi-hat charted on the hit
  selfrun  the peak belongs to a run of >= run_n evenly spaced peaks (charted crashes and candidates with p >= run_lo)
  above    the peak is at or above the crash threshold but was not charted (the decoder's two-hand-gem rule dropped it: a crash on a
           snare beat that also carries a hi-hat loses to the hi-hat when p_hat > p_crash)
Accepted candidates join the set of charted crashes (so a run is followed one hit at a time, `iters` rounds at most).
A candidate is dropped when a crash already sits within `min_gap` seconds, or a green tom is charted on its hit.
An accepted crash replaces any hi-hat / ride charted on the same hit (same tick or within 30 ms).
Study: experiments/post/hyst_*.py.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from . import config
from .labels import PAD_LANE, Pad
from .post import NORMAL, PNote, sort_notes
from .tempo import quantize

Y, B, G = int(Pad.Y_CYM), int(Pad.B_CYM), int(Pad.G_CYM)
HANDS = {int(p) for p in Pad if p != Pad.KICK}
RADIUS = 2

# Tuned on tune_small (experiments/post/hyst_tune*.py, hyst_confirm.py).  Two rules (a candidate passes if either holds):
#  1. bare + lattice: a bare hit (nothing else charted on it) on the lattice of two consecutive evenly spaced charted crashes, p_g >= 0.30.
#     This is the only rule that gained on all three splits in both metrics (about +0.0002 F1) and it never replaces a note.
#  2. selfrun: the peak is one of >= 5 evenly spaced green peaks with p_g >= 0.38 (charted crashes included), whatever is on the hit; the crash
#     replaces the hi-hat / ride there.  This rule is what recovers Blues Traveler - Hook 4:04-4:12; on human charts it is neutral (see report),
#     it is NOT supported by the corpus data on hi-hat hits (human charts keep the hi-hat 55-65% of the time even there).  0.38 was picked so
#     that the Hook peak at 0.39 qualifies; the tune_small curve is flat between 0.35 and 0.40.
# min_gap 0.15 s: 96% of the gaps between consecutive green cymbals in human charts are longer (tune_small, 17887 gaps).
RULE_BARE = {"need": ["bare", "lattice"], "lo": 0.30}
RULE_RUN = {"need": ["selfrun"], "lo": 0.35}  # 0.35 (was 0.38): the real pipeline gives 0.37 at Hook 4:09.85; tune_small is flat over 0.35-0.40
PARAMS = {
    "floor": 0.15,  # candidates below this are never considered
    "min_gap": 0.15,  # seconds: no two crashes closer than this
    "replace": True,  # the crash replaces a hi-hat / ride on the same hit
    "iters": 6,
    "w": 4.0, "pmin": 0.3, "pmax": 4.0, "kmax": 3, "tol_abs": 0.06, "tol_rel": 0.03, "kind_w": 4.0, "min_run": 2,
    "run_lo": 0.35, "run_n": 5,
    "rules": [RULE_BARE, RULE_RUN],
}
PARAMS_BARE = {**PARAMS, "rules": [RULE_BARE]}  # rule 1 only: replaces nothing, does not touch Hook


def _near(t: np.ndarray, ref: np.ndarray, tol: float) -> np.ndarray:
    if len(ref) == 0:
        return np.zeros(len(t), bool)
    i = np.searchsorted(ref, t)
    a = np.abs(t - ref[np.clip(i, 0, len(ref) - 1)])
    b = np.abs(t - ref[np.clip(i - 1, 0, len(ref) - 1)])
    return np.minimum(a, b) <= tol


def prox_dist(t: np.ndarray, C: np.ndarray) -> np.ndarray:
    """Distance (s) from each t to the nearest charted crash (inf if none)."""
    t = np.asarray(t, float)
    if len(C) == 0:
        return np.full(len(t), np.inf)
    i = np.searchsorted(C, t)
    return np.minimum(np.abs(t - C[np.clip(i, 0, len(C) - 1)]), np.abs(t - C[np.clip(i - 1, 0, len(C) - 1)]))


def lattice_fit(t: np.ndarray, C: np.ndarray, pmin=0.3, pmax=4.0, kmax=4, tol_abs=0.06, tol_rel=0.03):
    """-> (k, dev, period, run): best lattice fit of each t on the lattices of consecutive crash pairs (k = 0: none).
    run = number of consecutive, evenly spaced charted crashes (gap equal to the pair's within the tolerance) that carry the lattice
    (2 = just the pair). Ties on the deviation go to the longer run."""
    t = np.asarray(t, float)
    n = len(t)
    K = np.zeros(n, np.int64); D = np.full(n, np.inf); Pp = np.zeros(n); R = np.zeros(n, np.int64)
    if len(C) < 2:
        return K, D, Pp, R
    gap = np.diff(C)
    ok = np.flatnonzero((gap >= pmin) & (gap <= pmax))
    same = lambda a, b: abs(a - b) <= tol_abs + tol_rel * b
    for j in range(n):
        tj = t[j]
        lo_i = np.searchsorted(C, tj - kmax * pmax - 1.0)
        hi_i = np.searchsorted(C, tj + kmax * pmax + 1.0)
        for i in ok[(ok >= max(0, lo_i - 1)) & (ok <= hi_i)]:
            g = gap[i]
            for side, d in ((0, tj - C[i + 1]), (1, C[i] - tj)):
                if d <= 0:
                    continue
                k = int(round(d / g))
                if not 1 <= k <= kmax:
                    continue
                dev = abs(d - k * g)
                if dev > tol_abs + tol_rel * k * g:
                    continue
                run = 2
                if side == 0:  # forward from the pair: extend the chain backwards
                    x = i
                    while x - 1 >= 0 and same(C[x] - C[x - 1], g):
                        run += 1; x -= 1
                else:  # backward from the pair: extend the chain forwards
                    x = i + 1
                    while x + 1 < len(C) and same(C[x + 1] - C[x], g):
                        run += 1; x += 1
                if dev < D[j] - 1e-12 or (abs(dev - D[j]) <= 1e-12 and run > R[j]):
                    K[j], D[j], Pp[j], R[j] = k, dev, g, run
    return K, D, Pp, R


def kind_match(t: np.ndarray, C: np.ndarray, Ts: np.ndarray, Tk: np.ndarray, w: float = 4.0, tol: float = 0.06) -> np.ndarray:
    """Candidate's (snare, kick) accompaniment equals that of the nearest crash within w seconds."""
    t = np.asarray(t, float)
    out = np.zeros(len(t), bool)
    if len(C) == 0:
        return out
    cs, ck = _near(C, Ts, tol), _near(C, Tk, tol)
    ts, tk = _near(t, Ts, tol), _near(t, Tk, tol)
    i = np.searchsorted(C, t)
    for j in range(len(t)):
        c = [x for x in (i[j] - 1, i[j]) if 0 <= x < len(C)]
        x = min(c, key=lambda x: abs(C[x] - t[j]))
        out[j] = abs(C[x] - t[j]) <= w and cs[x] == ts[j] and ck[x] == tk[j]
    return out


def chain_len(t: np.ndarray, lo_gap=0.4, hi_gap=4.0, tol_abs=0.06, tol_rel=0.03) -> np.ndarray:
    """For each time of the sorted array t: length of the longest run of consecutive entries with equal gaps (within tolerance)
    that contains it; 1 when it belongs to no run."""
    n = len(t)
    out = np.ones(n, np.int64)
    if n < 2:
        return out
    g = np.diff(t)
    i = 0
    while i < n - 1:
        if not (lo_gap <= g[i] <= hi_gap):
            i += 1
            continue
        j = i
        while j + 1 < n - 1 and lo_gap <= g[j + 1] <= hi_gap and abs(g[j + 1] - g[i]) <= tol_abs + tol_rel * g[i]:
            j += 1
        out[i:j + 2] = np.maximum(out[i:j + 2], j - i + 2)
        i = j + 1
    return out


def _flags(t, p, C, TT, P):
    Ts, Tk = TT["s"], TT["k"]
    """dict of boolean arrays: which support forms hold for each candidate time given the crash set C."""
    K, _, _, R = lattice_fit(t, C, P["pmin"], P["pmax"], P["kmax"], P["tol_abs"], P["tol_rel"])
    return {"prox": prox_dist(t, C) <= P["w"], "lattice": (K > 0) & (R >= P.get("min_run", 2)), "kind": kind_match(t, C, Ts, Tk, P["kind_w"]),
            "bare": ~(_near(t, TT["s"], 0.06) | _near(t, TT["k"], 0.06) | _near(t, TT["t"], 0.06) | _near(t, TT["y"], 0.06) | _near(t, TT["b"], 0.06)),
            "nohat": ~_near(t, TT["y"], 0.06),
            "above": p >= P["th"]}


def select(t, p, C, TT, P):
    """Accepted candidates (bool mask over t) from the confident crash times C. Deterministic fixpoint, highest p first."""
    t = np.asarray(t, float); p = np.asarray(p, float)
    acc = np.zeros(len(t), bool)
    C = np.sort(np.asarray(C, float))
    # self-supported run: evenly spaced peaks (charted crashes and candidates alike) with p >= run_lo; static over the iterations
    pk = np.sort(np.concatenate([C, t[p >= P["run_lo"]]]))
    if len(pk):
        pk = pk[np.concatenate([[True], np.diff(pk) > 0.03])]
    ch = chain_len(pk, tol_abs=P["tol_abs"], tol_rel=P["tol_rel"])
    sr = np.where(p >= P["run_lo"], ch[np.clip(np.searchsorted(pk, t - 0.03), 0, len(pk) - 1)], 0) if len(pk) else np.zeros(len(t), np.int64)
    for _ in range(P["iters"]):
        todo = np.flatnonzero(~acc)
        if len(todo) == 0:
            break
        fl = _flags(t[todo], p[todo], C, TT, P)
        fl["selfrun"] = sr[todo] >= P["run_n"]
        good = np.zeros(len(todo), bool)
        for r in P["rules"]:
            m = p[todo] >= r["lo"]
            for f in r["need"]:
                m &= fl[f]
            good |= m
        cand = todo[good]
        cand = cand[np.argsort(-p[cand], kind="stable")]
        changed = False
        for j in cand:
            if prox_dist(np.array([t[j]]), C)[0] < P["min_gap"] - 1e-9:
                continue
            acc[j] = True; changed = True
            C = np.sort(np.append(C, t[j]))
        if not changed:
            break
    return acc


def apply(notes: list[PNote], ctx, params: dict | None = None) -> list[PNote]:
    P = params or PARAMS
    if ctx.probs is None or len(ctx.probs) == 0:
        return notes
    fps = config.FPS
    pg = np.asarray(ctx.probs[:, G], dtype=np.float32)
    th = float(ctx.thresholds[G])
    pk = (pg >= maximum_filter1d(pg, size=2 * RADIUS + 1, mode="constant")) & (pg >= P["floor"])
    f = np.flatnonzero(pk)
    if len(f) == 0:
        return notes
    nt = lambda pads: np.sort(np.array([n.time for n in notes if int(n.pad) in pads], dtype=np.float64))
    C = nt((G,))
    TT = {"s": nt((int(Pad.SNARE),)), "k": nt((int(Pad.KICK),)), "y": nt((Y,)), "b": nt((B,)), "t": nt((int(Pad.Y_TOM), int(Pad.B_TOM), int(Pad.G_TOM)))}
    t = f / fps
    keep = ~_near(t, C, 0.03)
    f, t = f[keep], t[keep]
    if len(f) == 0:
        return notes
    acc = select(t, pg[f], C, TT, {**P, "th": th})
    if not acc.any():
        return notes
    note_t = np.array([n.time for n in notes], dtype=np.float64)
    note_tick = np.array([n.tick for n in notes], dtype=np.int64)
    out = list(notes)
    new: list[PNote] = []
    for j in np.flatnonzero(acc):
        time = float(t[j])
        near = np.flatnonzero(np.abs(note_t - time) <= 0.03) if len(note_t) else np.array([], int)
        if len(near):
            tick = int(note_tick[near[np.argmin(np.abs(note_t[near] - time))]])
        else:
            tick = int(quantize(np.array([time]), np.array([G]), ctx.grid)[0])
        if any(n.tick == tick and PAD_LANE[n.pad] == PAD_LANE[Pad.G_CYM] and int(n.pad) != G for n in out):
            continue  # green tom on the hit
        if any(n.tick == tick and int(n.pad) == G for n in out):
            continue
        if P["replace"]:
            drop = [n for n in out if int(n.pad) in (Y, B) and (n.tick == tick or abs(n.time - time) <= 0.03)]
            out = [n for n in out if n not in drop]
        if len({int(n.pad) for n in out if n.tick == tick} & HANDS) >= 2:
            continue
        out.append(PNote(tick, time, Pad.G_CYM, float(ctx.prob_at(time, G)), NORMAL))
    return sort_notes(out)
