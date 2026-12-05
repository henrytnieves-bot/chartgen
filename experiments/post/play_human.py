"""Run the stage on human Expert charts: how many notes does it touch? (exact times, and re-quantised through the pipeline grid)."""
import sys, json; sys.path.insert(0, "experiments/post")
from play_common import *
import kit
from common import Corpus
from chartgen import post_play as pp

split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
c = Corpus(); by = {s["md5"]: s for s in c.songs}
songs = [by[s.md5] for s in kit.songs(split)] if split != "val" else c.val
tot = {"exact": [0, 0, {}], "requant": [0, 0, {}]}
per = []
for s in songs:
    for mode in ("exact", "requant"):
        if mode == "exact":
            notes, ctx = human_notes(s), FakeCtx()
        else:
            notes, ctx = requant_human(s)
        st = {}
        out = pp.apply(notes, ctx, stats=st)
        T = tot[mode]; T[0] += len(notes); T[1] += len(notes) - len(out)
        for k, v in st.items(): T[2][k] = T[2].get(k, 0) + v
        if mode == "exact": per.append(len(notes) - len(out))
for m, (n, r, st) in tot.items():
    print(split, m, "notes", n, "removed", r, f"({100*r/n:.4f}%)", st)
per = np.array(per); print("songs touched", int((per > 0).sum()), "/", len(per), "max removed in a song", per.max())
