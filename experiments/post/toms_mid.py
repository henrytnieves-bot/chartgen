"""Does the human data support moving some of B's low-tom (green) notes to blue? For every green tom of checkpoint B (after post_toms) matched
to a human tom, tabulate the human lane against fill context. usage: toms_mid.py <split>... ; prints leaf tables, saves OUT/mid_<split>.pkl"""
import sys, pickle, collections
import numpy as np
import toms_lib as L
from chartgen import post_toms as PT

def rows(key, split):
    c, by = L.SL.corpus(); R = []
    for m in L.md5s(split):
        r = L.load(key, m)
        if r is None: continue
        notes, ctx, ref = r; notes = PT.apply(notes, ctx)
        g = collections.OrderedDict()
        for n in notes:
            if int(n.pad) in L.TOMS: g.setdefault(n.tick, []).append(n)
        hits = [(float(np.mean([n.time for n in v])), [int(n.pad) for n in v], v) for v in g.values()]
        ht = [(t, [p for p in ps if p in L.TOMS]) for t, ps in L.groups_from_arrays(ref.times, ref.pads)]; ht = [x for x in ht if x[1]]
        hta = np.array([t for t, _ in ht])
        for i, (t, ps, v) in enumerate(hits):
            if len(ps) != 1 or ps[0] != 6: continue
            a, b = np.searchsorted(hta, t - 0.05, "left"), np.searchsorted(hta, t + 0.05, "right")
            hp = sorted({p for _, q in ht[a:b] for p in q})
            if len(hp) != 1: continue  # unmatched or ambiguous
            pv = hits[i - 1] if i and t - hits[i - 1][0] <= L.RUN_GAP else None
            nx = hits[i + 1] if i + 1 < len(hits) and hits[i + 1][0] - t <= L.RUN_GAP else None
            # two hits back / forward single lanes for "descending fill" pattern
            pv2 = hits[i - 2] if i > 1 and pv and hits[i - 1][0] - hits[i - 2][0] <= L.RUN_GAP else None
            R.append(dict(md5=m, human=hp[0], prv=pv[1] if pv else None, nxt=nx[1] if nx else None, prv2=pv2[1] if pv2 else None,
                          gprv=t - pv[0] if pv else 9, gnxt=nx[0] - t if nx else 9, p=v[0].prob, allp=[ctx.prob_at(t, q) for q in L.TOMS], tick=v[0].tick))
    return R
if __name__ == "__main__":
    for split in sys.argv[1:]:
        R = rows("B", split); pickle.dump(R, open(L.OUT / f"mid_{split}.pkl", "wb"))
        h = collections.Counter(r["human"] for r in R); n = len(R)
        print(split, "green toms of B matched to exactly one human tom:", n, {("YBG"[L.LANE[k]]): f"{v} ({100*v/n:.1f}%)" for k, v in sorted(h.items())})
        def lab(x): return "-" if x is None else "".join("YBG"[L.LANE[p]] for p in x)
        tab = collections.defaultdict(collections.Counter)
        for r in R: tab[(lab(r["prv"]), lab(r["nxt"]))][r["human"]] += 1
        print(" prev,next -> human lane counts (Y/B/G), P(B), only cells n>=40")
        for k, c in sorted(tab.items(), key=lambda kv: -sum(kv[1].values())):
            nn = sum(c.values())
            if nn >= 40: print(f"  {k}: n={nn} Y {c[2]} B {c[4]} G {c[6]}  P(B)={c[4]/nn:.2f} P(G)={c[6]/nn:.2f}")
