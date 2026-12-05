"""Table of model stacked-tom hits with probabilities, neighbours and the human outcome. usage: toms_table.py <split>... -> OUT/stacks_<key>_<split>.pkl"""
import sys, pickle
import toms_lib as L
import numpy as np

def build(key, split):
    c, by = L.SL.corpus(); rows = []
    for m in L.md5s(split):
        r = L.load(key, m)
        if r is None: continue
        notes, ctx, ref = r
        hits = {}
        for n in notes: hits.setdefault(n.tick, []).append(n)
        ticks = sorted(hits)
        th = [(tk, [n for n in hits[tk] if int(n.pad) in L.TOMS]) for tk in ticks]
        th = [(tk, v) for tk, v in th if v]
        tt = np.array([np.mean([n.time for n in v]) for _, v in th])
        ht = [(t, [p for p in ps if p in L.TOMS]) for t, ps in L.groups_from_arrays(ref.times, ref.pads)]
        ht = [x for x in ht if x[1]]; hta = np.array([t for t, _ in ht])
        for i, (tk, v) in enumerate(th):
            if len(v) < 2: continue
            t = tt[i]
            a, b = np.searchsorted(hta, t - 0.05, "left"), np.searchsorted(hta, t + 0.05, "right")
            hp = sorted({p for _, q in ht[a:b] for p in q})
            ps = [(int(n.pad), n.prob) for n in v]
            allp = [ctx.prob_at(t, p) for p in L.TOMS]
            prv = [(int(n.pad)) for n in th[i - 1][1]] if i and t - tt[i - 1] <= L.RUN_GAP else None
            nxt = [(int(n.pad)) for n in th[i + 1][1]] if i + 1 < len(th) and tt[i + 1] - t <= L.RUN_GAP else None
            snare = any(int(n.pad) == 1 for n in hits[tk]); kick = any(int(n.pad) == 0 for n in hits[tk])
            rows.append(dict(md5=m, tick=tk, time=t, pads=[p for p, _ in ps], probs=[q for _, q in ps], allp=allp,
                             prv=prv, nxt=nxt, gprv=t - tt[i - 1] if i else 9, gnxt=tt[i + 1] - t if i + 1 < len(th) else 9, human=hp, snare=snare, kick=kick))
    return rows

if __name__ == "__main__":
    for split in sys.argv[1:]:
        for key in "AB":
            rows = build(key, split)
            (L.OUT / f"stacks_{key}_{split}.pkl").write_bytes(pickle.dumps(rows))
            print(key, split, len(rows), flush=True)
