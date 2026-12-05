"""Per-hole table of model holes with features and the human label. Usage: streams_table.py <split> <A|B>"""
import sys, collections
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_lib as L
from streams_data import bundles, ctx_of
from chartgen import post_streams as PS
from chartgen.tempo import RES

def table(split, which, M=4, bs=None):
    """rows: dict(song, pad, cell|veto, occ, period, p, has, d)"""
    rows = []
    for si, b in enumerate(bs or bundles(split, which)):
        h = b["h"]; ctx = ctx_of(b)
        by = collections.defaultdict(set)
        for n in b["notes"]: by[n.tick].add(int(n.pad))
        for pad in PS.CYM_PADS:
            tk = np.array(sorted({n.tick for n in b["notes"] if n.pad == pad}))
            if len(tk) < 2 * M: continue
            holes, _, _ = PS.find_holes(tk, RES, M)
            PS.mark_periodic(holes, RES)
            hpt = np.sort(h["times"][h["pads"] == int(pad)])
            for hl in holes:
                tick = int(round(hl.tick)); t = float(ctx.tick_to_sec(tick))
                tol = max(1.0, PS.TOL_FRAC * hl.d)
                occ = PS._occupant_at(by, tick, int(pad), tol)
                oc = PS.classify(by, tick, int(pad), tol)
                cell = None if oc is None else f"{oc}_{'fine' if hl.d <= RES / 4 + 1 else 'coarse'}"
                p = ctx.prob_at(t, int(pad))
                has = bool(len(hpt) and np.abs(hpt - t).min() <= 0.05)
                rows.append(dict(song=b["md5"], which=which, pad=int(pad), cell=cell, occ=occ, period=int(hl.period_hole), p=p, has=has, d=round(hl.d / RES, 3), left=hl.left, right=hl.right))
    return rows

if __name__ == "__main__":
    split, which = sys.argv[1], sys.argv[2]
    rows = table(split, which)
    print(len(rows), "holes")
    for cell in ("free_coarse", "free_fine", "snare_coarse", "snare_fine", None):
        for per in (0, 1):
            r = [x for x in rows if x["cell"] == cell and x["period"] == per]
            if not r: continue
            line = f"{str(cell):13s} periodic={per} n={len(r):4d} songs={len({x['song'] for x in r}):3d} q={np.mean([x['has'] for x in r]):.2f} |"
            for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)):
                q = [x for x in r if lo <= x["p"] < hi]
                if q: line += f" p[{lo},{hi}) n={len(q)} q={np.mean([x['has'] for x in q]):.2f};"
            print(line)
