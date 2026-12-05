"""Distribution of playability measures on human Expert charts (tune_small, exact chart times)."""
import sys; sys.path.insert(0, "experiments/post")
from play_common import *
import json
import kit
from common import Corpus
from chartgen import post_play as pp

c = Corpus(); by = {s["md5"]: s for s in c.songs}
songs = [by[s.md5] for s in kit.songs("tune_small")]
agg = {k: [] for k in ("kick_gaps", "hand_gaps", "event_gaps", "hands_per_tick", "debris", "tick_gaps")}
burst = []; nn = 0; kick_min = []; hand_min = []
for s in songs:
    notes = human_notes(s); ctx = FakeCtx(); t = pp._times(notes, ctx); nn += len(notes)
    m = pp.measures(notes, t)
    for k in ("kick_gaps", "hand_gaps", "event_gaps", "hands_per_tick", "tick_gaps"):
        agg[k].append(m[k])
    burst.append(m["burst"].max())
    # different-pad pairs on adjacent distinct ticks
    ticks = sorted({n.tick for n in notes}); g = {}
    for i, n in enumerate(notes): g.setdefault(n.tick, []).append(i)
    d = []
    for a, b in zip(ticks[:-1], ticks[1:]):
        for i in g[a]:
            for j in g[b]:
                if notes[i].pad != notes[j].pad:
                    d.append(t[j] - t[i])
    agg["debris"].append(np.array(d))
A = {k: np.concatenate(v) for k, v in agg.items()}
ms = lambda a, q: np.percentile(a, q) * 1000
print("notes", nn, "songs", len(songs))
for k in ("kick_gaps", "hand_gaps", "event_gaps", "debris", "tick_gaps"):
    a = A[k]; print(k, "n", len(a), "pctiles(ms) 0.01/0.1/0.5/1/5:", [round(ms(a, q), 1) for q in (0.01, 0.1, 0.5, 1, 5)])
    for L in (15, 20, 25, 30, 35, 40, 50, 55, 60, 70, 80, 90, 100):
        print(f"   <{L}ms: {np.mean(a * 1000 < L) * 100:.3f}% ({int(np.sum(a*1000<L))})", end="")
    print()
h = A["hands_per_tick"]; print("hands per tick: n", len(h), "3+:", int(np.sum(h >= 3)), "share", np.mean(h >= 3))
b = np.array(burst); print("max strokes/hand in 1s per song: pctiles 50/90/99/100", np.percentile(b, [50, 90, 99, 100]), "n>=12", int(np.sum(b>=12)), ">=14", int(np.sum(b>=14)),">=16", int(np.sum(b>=16)))
