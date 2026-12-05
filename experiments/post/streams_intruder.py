"""Mirror case: lone cymbal notes that break a steady run by landing between slots. human (+ model if probs exist).
Usage: streams_intruder.py <split> [A|B]"""
import sys, collections
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_lib as L
import kit
from common import Corpus
from chartgen import post_streams as PS
from chartgen.tempo import RES
split = sys.argv[1]; which = sys.argv[2] if len(sys.argv) > 2 else None
M = 4
if which is None:
    c = Corpus(); d = {s["md5"]: s for s in c.songs}
    cnt = collections.defaultdict(collections.Counter)
    for sg in kit.songs(split):
        s = d[sg.md5]; h = L.load_human(sg.md5, c.ref(s), s["len"])
        for pad in PS.CYM_PADS:
            tk = np.unique(h["ticks"][h["pads"] == int(pad)])
            holes, nr, _ = PS.find_holes(tk, h["res"], M)
            intr = PS.find_intruders(tk, h["res"], M)
            C = cnt[pad.name]; C["slots"] += nr + len(holes); C["intr"] += len(intr)
            for i, dd in intr: C[f"d{round(dd/h['res'],2)}"] += 1
    for k, C in cnt.items(): print("human", k, dict(C), f"per100slots={100*C['intr']/C['slots']:.2f}")
else:
    from streams_data import bundles, ctx_of
    rows = []; cnt = collections.defaultdict(collections.Counter)
    for b in bundles(split, which):
        h = b["h"]; ctx = ctx_of(b)
        for pad in PS.CYM_PADS:
            nn = [n for n in b["notes"] if n.pad == pad]; tk = np.array(sorted({n.tick for n in nn}))
            holes, nr, _ = PS.find_holes(tk, RES, M); intr = PS.find_intruders(tk, RES, M)
            C = cnt[pad.name]; C["slots"] += nr + len(holes); C["intr"] += len(intr)
            hpt = np.sort(h["times"][h["pads"] == int(pad)]); pr = {n.tick: n for n in nn}
            for i, dd in intr:
                n = pr[int(tk[i])]
                has = bool(len(hpt) and np.abs(hpt - n.time).min() <= 0.05)
                C["human_has" if has else "spurious"] += 1
                rows.append((int(pad), n.prob, has))
    for k, C in cnt.items(): print(which, k, dict(C), f"per100slots={100*C['intr']/C['slots']:.2f}")
    for pad in (3, 5):
        r = [x for x in rows if x[0] == pad]
        for lo, hi in ((0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, 1.01)):
            q = [x for x in r if lo <= x[1] < hi]
            if q: print(f" pad{pad} prob[{lo},{hi}) n={len(q)} human_has={np.mean([x[2] for x in q]):.2f}")
