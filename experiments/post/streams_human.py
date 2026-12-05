"""Step 1: human hole rates on the original charts of a split (tick-exact, own resolution)."""
import sys, json, collections
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_lib as L
import kit
from common import Corpus
from chartgen import post_streams as PS
from chartgen.labels import Pad

split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
c = Corpus(); d = {s["md5"]: s for s in c.songs}
songs = kit.songs(split)
Ms = [2, 3, 4, 5, 6, 8]
cnt = {M: collections.defaultdict(lambda: collections.Counter()) for M in Ms}  # M -> (pad,d) -> Counter
nsk = 0
for sg in songs:
    s = d[sg.md5]
    h = L.load_human(sg.md5, c.ref(s), s["len"])
    if h is None:
        nsk += 1; continue
    res, ticks, pads = h["res"], h["ticks"], h["pads"]
    by = collections.defaultdict(set)
    for t, p in zip(ticks, pads): by[int(t)].add(int(p))
    for pad in PS.CYM_PADS:
        tk = np.unique(ticks[pads == int(pad)])
        for M in Ms:
            holes, nrun, cl = PS.find_holes(tk, res, M)
            C = cnt[M][(pad.name, "all")]
            C["songs_with_run"] += int(nrun > 0); C["run_notes"] += nrun
            for hl in holes:
                dd = hl.d; sp = round(dd / res, 3)
                occ = PS._occupant_at(by, hl.tick, int(pad), max(1.0, 0.03 * dd))
                for key in ((pad.name, "all"), (pad.name, sp)):
                    cnt[M][key]["holes"] += 1; cnt[M][key][occ] += 1
            # per-spacing run notes: recompute claimed per spacing by single-spacing calls
            for sp in PS.SPACINGS:
                hh, nr, _ = PS.find_holes(tk, res, M, spacings=(sp,))
                cnt[M][(pad.name, round(sp, 3))]["run_notes"] += nr
print("skipped", nsk, "of", len(songs))
for M in Ms:
    print(f"\n=== M (min notes each side) = {M}")
    for (pn, sp), C in sorted(cnt[M].items(), key=lambda x: (x[0][0], str(x[0][1]))):
        holes = C["holes"]; slots = C["run_notes"] + holes
        if slots == 0: continue
        occ = {k: C[k] for k in ("nothing", "kick", "snare", "tom", "crash", "other_cym") if C[k]}
        print(f"{pn:6s} sp={sp!s:6s} run_notes={C['run_notes']:7d} holes={holes:5d} per100slots={100*holes/slots:5.2f}  {occ}")
