"""Shared helpers for the tom-fill stage experiments (corpus songs, cached probs, notes built as infer does, scoring)."""
import os, sys
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt"); sys.path.insert(0, "src")
from pathlib import Path
import collections
import numpy as np
import snare_lib as SL
from chartgen import config
from chartgen.events import decode, Events, class_counts, micro_f1, prf
from chartgen.tempo import build_grid, quantize
from chartgen.labels import Pad
from chartgen.post import PNote, Ctx, sort_notes

OUT = Path("/Volumes/maxone/chartgen/post/toms"); OUT.mkdir(parents=True, exist_ok=True)
TOMS = (int(Pad.Y_TOM), int(Pad.B_TOM), int(Pad.G_TOM))
LANE = {2: 0, 4: 1, 6: 2}

def md5s(split): return SL.split_md5s()[split]

def load(key, md5, feats=False):
    """-> (notes, ctx, ref Events) built as infer.chart_song does (grid = the human chart's beats), or None."""
    c, by = SL.corpus(); s = by[md5]
    f = SL.PROBS / key / f"{md5}.npy"
    if not f.exists(): return None
    probs = np.load(f).astype(np.float32); th = SL.thresholds(key)
    ev = decode(probs, th)
    grid = build_grid(np.asarray(s["beats"]), np.asarray(s["downbeats"]), s["len"] / config.FPS)
    ticks = quantize(ev.times, ev.pads, grid)
    ctx = Ctx(probs=probs, feats=c.song_feats(s) if feats else np.zeros((1, 84), np.float32), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
    first = {}
    for t, p, tm in zip(ticks, ev.pads, ev.times): first.setdefault((int(t), int(p)), float(tm))
    ct = {k[0] for k in first if k[1] == int(Pad.G_CYM)}
    notes = sort_notes([PNote(t, tm, Pad(p), ctx.prob_at(tm, p)) for (t, p), tm in first.items() if not (p == int(Pad.B_CYM) and t in ct)])
    return notes, ctx, c.ref(s)

def to_events(notes, ctx):
    t = ctx.tick_to_sec(np.array([n.tick for n in notes])) if notes else np.zeros(0)
    return Events(np.asarray(t, float), np.array([int(n.pad) for n in notes], np.int8)).sorted()

def merge_low(ev):
    p = ev.pads.copy(); p[p == int(Pad.B_TOM)] = int(Pad.G_TOM)
    return Events(ev.times, p).sorted()

def score(notes, ctx, ref):
    """-> (strict counts [8,3], merged counts [8,3])  (merged: b_tom folded into g_tom on both sides)."""
    e = to_events(notes, ctx)
    return class_counts(e, ref), class_counts(merge_low(e), merge_low(ref))

def f1s(cs, cm):
    tomc = lambda c: prf(*(c[[2, 4, 6]].sum(0)))[2]
    return dict(f1=micro_f1(cs), f1m=micro_f1(cm), tomf1=tomc(cs), tomf1m=tomc(cm))

def groups_from_arrays(times, pads, tol=1e-4):
    """human chart -> list of (time, set(pads)) per simultaneous hit"""
    d = collections.OrderedDict()
    for t, p in zip(times, pads):
        d.setdefault(round(float(t) / tol), []).append(int(p))
    return [(k * tol, sorted(set(v))) for k, v in sorted(d.items())]

def groups_from_notes(notes):
    d = collections.OrderedDict()
    for n in notes: d.setdefault(n.tick, []).append(n)
    return [(float(np.mean([n.time for n in v])), sorted({int(n.pad) for n in v})) for _, v in d.items()]

RUN_GAP = 0.40  # seconds: toms closer than this belong to one fill run

def hit_stats(groups):
    """groups: [(time, pads)] -> Counter of tom-note and hit statistics."""
    C = collections.Counter()
    th = [(t, [p for p in ps if p in TOMS], ps) for t, ps in groups]
    th = [x for x in th if x[1]]
    for i, (t, tp, ps) in enumerate(th):
        k = len(tp); C["tom_hits"] += 1; C[f"hits_{k}"] += 1; C["tom_notes"] += k; C[f"notes_in_{k}"] += k
        if k >= 2:
            C["pair_" + "+".join("YBG"[LANE[p]] for p in tp)] += 1
        sn = 1 in ps
        C["tom_hits_snare"] += sn; C["tom_notes_snare"] += k * sn
        C["tom_hits_kick"] += (0 in ps)
        gp = t - th[i - 1][0] if i else 9; gn = th[i + 1][0] - t if i + 1 < len(th) else 9
        pos = "iso" if gp > RUN_GAP and gn > RUN_GAP else "start" if gp > RUN_GAP else "end" if gn > RUN_GAP else "mid"
        if k >= 2: C["pos_" + pos] += 1
        C["pos_all_" + pos] += 1
        if i and gp <= RUN_GAP and k == 1 and len(th[i - 1][1]) == 1:
            a, b = LANE[th[i - 1][1][0]], LANE[tp[0]]
            C["step_stay" if a == b else "step_down" if b > a else "step_up"] += 1
            C[f"tr_{'YBG'[a]}{'YBG'[b]}"] += 1
    return C
