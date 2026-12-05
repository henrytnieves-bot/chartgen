"""Shared calibration helpers for the snare stage (corpus songs, probabilities from the shared cache, grids from the human beats)."""
import os, sys, json, pickle
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np
from chartgen import config
from chartgen.events import decode, Events, match_count, prf, TOL
from chartgen.tempo import build_grid, quantize, RES
from chartgen.labels import Pad
from chartgen.post import PNote, Ctx, sort_notes, NORMAL, GHOST, ACCENT

OUT = Path("/Volumes/maxone/chartgen/post/snare")
PROBS = Path("/Volumes/maxone/chartgen/post/probs")
CK = {"A": "/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt",
      "B": "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt"}
_corpus = {}

def corpus():
    if not _corpus:
        import common
        c = common.Corpus()
        _corpus["c"] = c; _corpus["by"] = {s["md5"]: s for s in c.songs}
    return _corpus["c"], _corpus["by"]

def split_md5s():
    import kit
    c, by = corpus()
    return {"tune_small": [s.md5 for s in kit.songs("tune_small")], "holdout_small": [s.md5 for s in kit.songs("holdout_small")],
            "val": [s["md5"] for s in c.val]}

def thresholds(key):
    p = OUT / f"thr_{key}.npy"
    if not p.exists():
        import torch
        ck = torch.load(CK[key], map_location="cpu", weights_only=False)
        np.save(p, np.asarray(ck["thresholds"], np.float32))
    return np.load(p)

def load_item(key, md5, probs=None):
    """-> dict(ctx, notes (decoded, quantised, sorted PNotes), ref Events) or None when probs are missing."""
    c, by = corpus()
    s = by[md5]
    f = PROBS / key / f"{md5}.npy"
    if probs is None:
        if not f.exists():
            return None
        probs = np.load(f).astype(np.float32)
    th = thresholds(key)
    ev = decode(probs, th)
    end = s["len"] / config.FPS
    grid = build_grid(np.asarray(s["beats"]), np.asarray(s["downbeats"]), end)
    ticks = quantize(ev.times, ev.pads, grid)
    notes = []
    seen = set()
    for t, tk, p, pr in zip(ev.times, ticks, ev.pads, ev.probs):
        k = (int(tk), int(p))
        if k in seen:
            continue
        seen.add(k)
        notes.append(PNote(int(tk), float(t), Pad(int(p)), float(pr)))
    ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=None, grid=grid, thresholds=th)
    return {"md5": md5, "ctx": ctx, "notes": sort_notes(notes), "ref": c.ref(s), "seconds": end}

def counts(notes, ref, tol=TOL):
    """per-pad [tp, n_est, n_ref] matched on seconds."""
    out = np.zeros((8, 3), np.int64)
    for p in range(8):
        e = np.sort([n.time for n in notes if int(n.pad) == p])
        r = ref.times[ref.pads == p]
        out[p] = (match_count(np.asarray(e), r), len(e), len(r))
    return out

def f1_of(cnt):
    return prf(*cnt)[2]

def match_mask(e, r, tol=TOL):
    """Greedy one-to-one matching of sorted est times e to sorted ref times r (as chartgen.events.match_count). bool mask over e."""
    m = np.zeros(len(e), bool); i = j = 0
    while i < len(e) and j < len(r):
        d = e[i] - r[j]
        if abs(d) <= tol: m[i] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return m


def match_pairs(e, r, tol=TOL):
    """Greedy matching as match_mask; returns array j (index into r) per e, -1 when unmatched."""
    j_of = np.full(len(e), -1); i = j = 0
    while i < len(e) and j < len(r):
        d = e[i] - r[j]
        if abs(d) <= tol: j_of[i] = j; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return j_of
