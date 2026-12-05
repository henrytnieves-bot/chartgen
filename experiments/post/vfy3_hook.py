import sys, json; sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from chartgen import infer, post_rescue as PR
from chartgen.charts import parse_dot_chart
from chartgen.events import decode
from chartgen.post import Ctx, PNote, NORMAL
from chartgen.labels import Pad
from chartgen.tempo import Grid, quantize
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
EV = [211.45,213.57,219.36,229.50,236.71,242.29,245.35,246.79,248.24,249.66,251.10,253.54]
fmt = lambda t: f"{int(t//60)}:{t%60:05.2f}"
z = np.load("/Volumes/maxone/chartgen/post/testsongs/Blues_Traveler_-_Hoo.npz"); P = z["PB"].astype(np.float32); F = z["feats"].astype(np.float32)
ch = parse_dot_chart(Path("test_charts/out/Blues Traveler - Hook (chartgen v3)/notes.chart"), "expert")
grid = Grid(ch.tempo.beat_times(len(P)/100 + 10), [], [])
ctx = Ctx(probs=P, feats=F, drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=TH)
ev = decode(P, TH); base = infer.model_pnotes(ev, quantize(ev.times, ev.pads, grid), ctx)
b, _ = infer.postprocess(list(base), ctx, infer.STAGES, log=lambda *_: None)
bk = {(n.tick, int(n.pad)) for n in b}
for thr in (0.24, 0.15, 0.10, 0.05):
    a = PR.apply(list(b), ctx, thr)
    new = sorted(n.time for n in a if (n.tick, int(n.pad)) not in bk)
    hit = [fmt(e) for e in EV if new and min(abs(np.array(new) - e)) <= 0.1]
    print(thr, "added", [fmt(t) for t in new], "events rescued", hit, "first minute", [fmt(t) for t in new if t < 60])
print("green notes before in first 60s:", sum(1 for n in b if int(n.pad)==7 and n.time<60), "total green", sum(1 for n in b if int(n.pad)==7))
# edge cases
g = Grid(np.arange(0, 300) * 0.5, [], [])
for name, notes, Fx in [("empty", [], F), ("one", [PNote(480, 1.0, Pad.SNARE, 0.9, NORMAL)], F), ("nofeats", b[:5], None), ("short", b[:5], F[:100]),
                         ("dense", [PNote(i*10, i*0.0104, Pad(1 + i % 7), 0.9, NORMAL) for i in range(3000)], F)]:
    c2 = Ctx(probs=P, feats=Fx, drums_mono=None, grid=grid, thresholds=TH)
    try:
        o = PR.apply(list(notes), c2, 0.0); o2 = PR.apply(list(notes), c2, 0.0); print(name, "ok", len(notes), "->", len(o), "det", o == o2)
    except Exception as e: print(name, "FAIL", repr(e))
