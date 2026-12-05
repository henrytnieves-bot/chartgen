"""Invariants of the crashrun stage on tune_small + holdout_small: determinism, no duplicate (tick,pad), one gem per lane, <=2 hand gems, no two crashes closer than min_gap, input untouched."""
import sys; sys.path.insert(0, "experiments/post")
import collections
import hyst_sim as S
from chartgen import post_crashrun as H, infer
from chartgen.labels import PAD_LANE
bad = collections.Counter(); n = 0
for split in ("tune_small", "holdout_small"):
    for sg in S.prepare(split):
        ctx = S.ctx_of(sg); base = list(sg["base"]); snap = list(base)
        a = H.apply(list(base), ctx); b = H.apply(list(base), ctx); n += 1
        bad["nondeterministic"] += a != b; bad["input mutated"] += base != snap
        by = collections.defaultdict(list)
        for x in a: by[x.tick].append(x.pad)
        bad["dup"] += sum(len(v) != len(set(v)) for v in by.values())
        bad["lane"] += sum(len({PAD_LANE[p] for p in v}) != len(v) for v in by.values())
        bad["hands>2"] += sum(sum(int(p) != 0 for p in v) > 2 for v in by.values())
        bad["ride+crash tick"] += sum((5 in map(int, v) and 7 in map(int, v)) for v in by.values())
        bad["unsorted"] += a != sorted(a, key=lambda x: (x.tick, int(x.pad)))
        cr = sorted(x.time for x in a if int(x.pad) == 7)
        new = [x for x in a if int(x.pad) == 7 and x not in base]
        for x in new: bad["new crash closer than min_gap to another crash"] += any(abs(x.time - c) < H.PARAMS["min_gap"] - 1e-9 and c != x.time for c in cr)
        c0 = sum(1 for x in base if int(x.pad) == 7)
print("songs", n, dict(bad))
