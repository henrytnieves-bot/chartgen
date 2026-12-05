"""post_crash added-note invariants on a valid dense input (no lane clashes) with high cymbal probabilities."""
import numpy as np
from chartgen import post_crash as PC
from chartgen.labels import Pad, PAD_LANE
from chartgen.post import Ctx, PNote, sort_notes
from chartgen.tempo import Grid
rng = np.random.default_rng(3); T = 3000
P = (rng.random((T, 8)) ** 2).astype(np.float32).clip(0, .999)
ctx = Ctx(probs=P, feats=None, drums_mono=None, grid=Grid(np.arange(0, 70) * 0.5, [], []), thresholds=np.full(8, .5, np.float32))
notes = []; used = set()
for t in range(0, 380, 3):
    pads = [int(x) for x in rng.choice(8, size=int(rng.integers(1, 3)), replace=False)]
    if len({PAD_LANE[Pad(p)] for p in pads}) == len(pads): notes += [PNote(t, t / 384, Pad(p), .6) for p in pads]
notes = sort_notes(notes); a = PC.apply(list(notes), ctx)
have = {(n.tick, int(n.pad)) for n in notes}; by = {}
for n in notes: by.setdefault(n.tick, set()).add(int(n.pad))
viol = dict(lane=0, ride_on_crash=0, hands=0, dup=0)
for n in a:
    if (n.tick, int(n.pad)) in have: continue
    h = by.get(n.tick, set())
    viol["lane"] += any(PAD_LANE[Pad(q)] == PAD_LANE[n.pad] for q in h)
    viol["ride_on_crash"] += int(n.pad) == 5 and 7 in h
    viol["hands"] += len(h - {0}) >= 2
    by.setdefault(n.tick, set()).add(int(n.pad))
viol["dup"] = len(a) - len({(n.tick, int(n.pad)) for n in a})
print(len(notes), "->", len(a), viol)
