"""Run post_crash and post_toms on 30 human Expert charts (val songs, B probabilities from cache). Counts of removed / added notes."""
import sys, os, collections
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L
from common import Corpus
from chartgen import post_crash as PC, post_toms as PT, infer
from chartgen.labels import Pad
from chartgen.post import Ctx, PNote, sort_notes
c = Corpus(); th = L.thresholds("B"); holder = {}
tot = collections.Counter(); per = collections.defaultdict(collections.Counter); n = 0; ex = []
for s in c.val:
    if n >= 30: break
    h = L.load_human(s["md5"], c.ref(s), s["len"])
    if h is None: continue
    probs = L.probs_for("B", s["md5"], lambda: c.song_feats(s), holder); grid = L.chart_grid(h)
    ctx = Ctx(probs=probs, feats=None, drums_mono=None, grid=grid, thresholds=th)
    tk = L.human_to_192(h); tm = ref_t = c.ref(s).times
    first = {}
    for t, p, x in zip(tk.tolist(), h["pads"].tolist(), tm.tolist()): first.setdefault((t, int(p)), x)
    notes = sort_notes([PNote(t, x, Pad(p), ctx.prob_at(x, p)) for (t, p), x in first.items()]); n += 1
    tot["notes"] += len(notes)
    for name, mod in (("crash", PC), ("toms", PT), ("crash+ridefix", None)):
        if mod is None: out = sort_notes(infer.ride_under_crash(PC.apply(list(notes), ctx)))
        else: out = mod.apply(list(notes), ctx)
        a = {(x.tick, int(x.pad)) for x in out}; b = {(x.tick, int(x.pad)) for x in notes}
        tot[name + "_added"] += len(a - b); tot[name + "_removed"] += len(b - a)
        for t, p in a - b: per[name][f"+{Pad(p).name}"] += 1
        for t, p in b - a: per[name][f"-{Pad(p).name}"] += 1
print("songs", n, dict(tot)); print({k: dict(v) for k, v in per.items()})
