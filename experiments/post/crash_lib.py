"""Peak tables for the crash-recovery experiments (checkpoint B, cached probabilities)."""
import sys, pickle
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
from chartgen import config
from chartgen.events import candidates, decode, prf, match_count
from chartgen.labels import Pad
from crash_data import load, OUT

FPS = config.FPS
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
PY, PB, PG = int(Pad.Y_CYM), int(Pad.B_CYM), int(Pad.G_CYM)

def near_any(t_query, t_ref, tol):
    """bool per query: any ref within tol."""
    if len(t_ref) == 0: return np.zeros(len(t_query), bool)
    i = np.searchsorted(t_ref, t_query)
    a = np.abs(t_query - t_ref[np.clip(i, 0, len(t_ref) - 1)]); b = np.abs(t_query - t_ref[np.clip(i - 1, 0, len(t_ref) - 1)])
    return np.minimum(a, b) <= tol

def local_max(x, f, r):
    a, b = max(0, f - r), min(len(x), f + r + 1)
    return float(x[a:b].max())

def song_table(sg, floor=0.10, th=TH):
    """One row per local peak (radius 2) of y/b/g cymbal probability >= floor (any column)."""
    P = sg["probs"].astype(np.float32); T = len(P)
    cand = candidates(P, floor=floor)
    dec = decode(P, th)
    # decoded cymbal times per pad (model charted)
    dt = {p: np.sort(dec.times[dec.pads == p]) for p in (PY, PB, PG)}
    ht = sg["htimes"]; hp = sg["hpads"]
    hc = {p: np.sort(ht[hp == p]) for p in (3, 5, 7)}
    hcany = np.sort(ht[np.isin(hp, [3, 5, 7])])
    hbg = np.sort(ht[np.isin(hp, [5, 7])])
    hsn = np.sort(ht[hp == 1])
    rows = []
    for col in (PY, PB, PG):
        fr = np.flatnonzero(cand[:, col] & (P[:, col] >= th[col] * 0 + floor))
        if len(fr) == 0: continue
        t = fr / FPS
        R = {"song": np.full(len(fr), 0), "col": np.full(len(fr), col), "frame": fr, "t": t, "p": P[fr, col],
             "pg": np.array([local_max(P[:, 7], f, 2) for f in fr]), "pb": np.array([local_max(P[:, 5], f, 2) for f in fr]),
             "py": np.array([local_max(P[:, 3], f, 2) for f in fr]),
             "pyw": np.array([local_max(P[:, 3], f, 3) for f in fr]),
             "pbw": np.array([local_max(P[:, 5], f, 3) for f in fr]), "pgw": np.array([local_max(P[:, 7], f, 3) for f in fr])}
        R["above"] = R["p"] >= th[col]
        # model-charted cymbals within 3 frames (60 ms) of the peak
        for p, nm in ((PY, "dy"), (PB, "db"), (PG, "dg")):
            R[nm] = near_any(t, dt[p], 3 / FPS)
        for p, nm in ((3, "hy"), (5, "hb"), (7, "hg")):
            R[nm] = near_any(t, hc[p], 0.05)
        R["hany"] = near_any(t, hcany, 0.05); R["hbg"] = near_any(t, hbg, 0.05); R["hsn"] = near_any(t, hsn, 0.05)
        R["htom"] = near_any(t, np.sort(ht[np.isin(hp, [2, 4, 6])]), 0.05)
        # context: sub-threshold peaks of g >= .15 within +-2 s ; decoded time-keeping (y/b) notes within +-2 s
        allg = np.flatnonzero(cand[:, PG] & (P[:, PG] >= 0.15) & (P[:, PG] < th[PG])) / FPS
        allp = np.flatnonzero(cand[:, PB] & (P[:, PB] >= 0.15) & (P[:, PB] < th[PB])) / FPS
        tk = np.sort(np.concatenate([dt[PY], dt[PB]]))
        def cnt(arr, w):
            return np.searchsorted(arr, t + w) - np.searchsorted(arr, t - w)
        R["ctx_sub_g"] = cnt(allg, 2.0); R["ctx_sub_b"] = cnt(allp, 2.0); R["ctx_tk"] = cnt(tk, 2.0)
        R["ctx_tk4"] = cnt(tk, 4.0); R["ctx_dg"] = cnt(dt[PG], 2.0); R["ctx_db"] = cnt(dt[PB], 2.0); R["ctx_dy"] = cnt(dt[PY], 2.0)
        R["ctx_sub_g4"] = cnt(allg, 4.0)
        R["pdrum"] = np.array([float(P[max(0, f - 3):f + 4][:, [0, 1, 2, 4, 6]].max()) for f in fr])
        R["psn"] = np.array([float(P[max(0, f - 3):f + 4][:, 1].max()) for f in fr])
        R["pkick"] = np.array([float(P[max(0, f - 3):f + 4][:, 0].max()) for f in fr])
        # regular run of sub-threshold g peaks: neighbours (not y/b/g-charted) at 0.1-0.4 s spacing both sides
        gp = np.sort(allg)
        prev = np.where(np.searchsorted(gp, t - 1e-6) > 0, t - gp[np.clip(np.searchsorted(gp, t - 1e-6) - 1, 0, max(0, len(gp) - 1))] if len(gp) else 9, 9)
        nxt = np.where(np.searchsorted(gp, t + 1e-6) < len(gp), gp[np.clip(np.searchsorted(gp, t + 1e-6), 0, max(0, len(gp) - 1))] - t if len(gp) else 9, 9)
        R["gap_prev"] = prev; R["gap_next"] = nxt
        rows.append(R)
    return rows

def table(split, floor=0.10):
    bs = load(split); out = {}
    for si, sg in enumerate(bs):
        for R in song_table(sg, floor):
            R["song"][:] = si
            for k, v in R.items(): out.setdefault(k, []).append(v)
    T = {k: np.concatenate(v) for k, v in out.items()}
    T["md5"] = [s["md5"] for s in bs]
    return T
