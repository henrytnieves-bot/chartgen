"""post_rescue invariants at a deliberately low bar (many notes added): pure (input untouched, same output twice), added notes are green cymbals, never on a tick with a cymbal,
never a third hand note, never two gems in the green lane, spacing >= SPACING from every other crash.  usage: CHARTGEN_CACHE=.. uv run python experiments/post/rescue_invariants.py"""
import os, sys, copy; os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np, streams_lib as L
from common import Corpus
from crash_data import load
from chartgen import post_rescue as PR
from chartgen.labels import PAD_LANE, Pad
from chartgen.post import Ctx
from chartgen.tempo import Grid
c = Corpus(); d = {s["md5"]: s for s in c.songs}; bs = load("tune_small")[:40]; bad = dict(impure=0, nondet=0, cym_tick=0, hands=0, lane=0, spacing=0, notgreen=0); added = 0
for b in bs:
    probs = b["probs"].astype(np.float32); grid = Grid(b["knots"], [], []); base = L.model_notes(probs, b["th"], grid)
    ctx = Ctx(probs=probs, feats=c.song_feats(d[b["md5"]]), drums_mono=None, grid=grid, thresholds=b["th"])
    snap = copy.deepcopy(base); o1 = PR.apply(base, ctx, 0.02); o2 = PR.apply(base, ctx, 0.02)
    bad["impure"] += snap != base; bad["nondet"] += o1 != o2
    bk = {(n.tick, int(n.pad)) for n in base}; new = [n for n in o1 if (n.tick, int(n.pad)) not in bk]; added += len(new)
    by = {}
    for n in o1: by.setdefault(n.tick, []).append(int(n.pad))
    bt = {}
    for n in base: bt.setdefault(n.tick, []).append(int(n.pad))
    for n in new:
        bad["notgreen"] += int(n.pad) != 7
        bad["cym_tick"] += any(q in (3, 5, 7) for q in bt.get(n.tick, []))
        bad["hands"] += sum(q != 0 for q in by[n.tick]) > 2
        bad["lane"] += len({PAD_LANE[Pad(q)] for q in by[n.tick]}) != len(by[n.tick])
        others = [m.time for m in o1 if int(m.pad) == 7 and m is not n]; bad["spacing"] += any(abs(m - n.time) < PR.SPACING - 1e-9 for m in others)
print("songs", len(bs), "notes added at thr 0.02:", added, "violations:", bad)
