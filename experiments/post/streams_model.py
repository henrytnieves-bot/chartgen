"""Step 2: hole rates of model output (quantised on the chart's own tempo map) and whether each model hole is a human hole.
Usage: streams_model.py <split> <A|B> [M]"""
import sys, collections
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_lib as L
from streams_data import bundles, ctx_of
from chartgen import post_streams as PS
from chartgen.labels import Pad
from chartgen.tempo import RES

split, which = sys.argv[1], sys.argv[2]
M = int(sys.argv[3]) if len(sys.argv) > 3 else PS.MIN_SIDE
cnt = collections.defaultdict(collections.Counter)
for b in bundles(split, which):
    h = b["h"]; hk = L.human_to_192(h)
    hp = {int(p): np.unique(hk[h["pads"] == int(p)]) for p in PS.CYM_PADS}
    by = collections.defaultdict(set)
    for n in b["notes"]: by[n.tick].add(int(n.pad))
    for pad in PS.CYM_PADS:
        tk = np.array(sorted({n.tick for n in b["notes"] if n.pad == pad}))
        holes, nrun, _ = PS.find_holes(tk, RES, M)
        C = cnt[pad.name]; C["run_notes"] += nrun; C["holes"] += len(holes)
        for hl in holes:
            occ = PS._occupant_at(by, hl.tick, int(pad), max(1.0, 0.03 * hl.d))
            tol = max(1.0, 0.03 * hl.d)
            hh = hp[int(pad)]
            has = bool(len(hh) and np.abs(hh - hl.tick).min() <= tol * 2)
            C[f"occ_{occ}"] += 1
            C["human_note_there" if has else "human_hole"] += 1
for pn, C in cnt.items():
    slots = C["run_notes"] + C["holes"]
    print(f"{which} {pn} run_notes={C['run_notes']} holes={C['holes']} per100slots={100*C['holes']/max(1,slots):.2f} "
          f"miss(human note there)={C['human_note_there']} real gap(human hole)={C['human_hole']} "
          + str({k[4:]: v for k, v in C.items() if k.startswith('occ_')}))
