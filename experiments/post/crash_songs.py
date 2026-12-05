"""The user's three test songs (checkpoint B saved probabilities): crash notes before / after, per 15 s; Hook 4:00-4:45."""
import sys, glob, os, json; sys.path.insert(0, "experiments/post")
import numpy as np
from pathlib import Path
from chartgen import infer
from chartgen.charts import parse_dot_chart
from chartgen.events import decode
from chartgen.post import Ctx
from chartgen.tempo import Grid, quantize
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
KEY = {"Blues_Traveler_-_Hoo": "Blues Traveler - Hook", "The_Cruel_Angel's_Th": "Evangelion Finally - A Cruel Angel's Thesis", "The_Mighty_Mighty_Bo": "The Mighty Mighty Bosstones - The Impression That I Get"}
AFTER = ("snare", "crash", "streams", "play")
out = {}
for k, nm in KEY.items():
    z = np.load(f"/Volumes/maxone/chartgen/post/testsongs/{k}.npz"); P = z["PB"].astype(np.float32); feats = z["feats"].astype(np.float32)
    ch = parse_dot_chart(Path(f"test_charts/out/{nm} (chartgen v3)/notes.chart"), "expert")
    end = len(P) / 100.0
    knots = ch.tempo.beat_times(end + 10)
    grid = Grid(knots, [], [])
    ctx = Ctx(probs=P, feats=feats, drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=TH)
    ev = decode(P, TH); ticks = quantize(ev.times, ev.pads, grid); base = infer.model_pnotes(ev, ticks, ctx)
    b, _ = infer.postprocess(list(base), ctx, infer.STAGES, log=lambda *_: None)
    a, st = infer.postprocess(list(base), ctx, AFTER, log=lambda *_: None)
    # reproduction check against the existing v3 chart (expert)
    rep = sorted((n.tick, int(n.pad)) for n in b); real = sorted((int(round(float(x) * 192)), int(p)) for x, p in zip(grid.sec_to_beat(ch.times), ch.pads))
    rs = set(real); same = sum((x in rs) for x in rep)
    print(f"== {nm}: chart v3 notes {len(real)}, reproduced {len(rep)} ((tick, pad) identical in {same}); green v3 {sum(p==7 for _,p in real)} repro {sum(int(n.pad)==7 for n in b)}")
    cnt = lambda ns, pad: np.array([n.time for n in ns if int(n.pad) == pad])
    tb, ta = cnt(b, 7), cnt(a, 7)
    nb = int(np.ceil(end / 15))
    hb = np.histogram(tb, bins=np.arange(0, nb * 15 + 1, 15))[0]; ha = np.histogram(ta, bins=np.arange(0, nb * 15 + 1, 15))[0]
    rb = np.histogram(cnt(b, 5), bins=np.arange(0, nb * 15 + 1, 15))[0]; ra = np.histogram(cnt(a, 5), bins=np.arange(0, nb * 15 + 1, 15))[0]
    print("  crash (green cymbal) notes per 15 s window, before -> after:")
    print("  " + " ".join(f"{int(i*15//60)}:{int(i*15%60):02d}:{hb[i]}>{ha[i]}" for i in range(nb)))
    print("  total green before", int(hb.sum()), "after", int(ha.sum()), "| blue (ride) before", int(rb.sum()), "after", int(ra.sum()), "| added by crash stage", st["crash"].get("added"), st["crash"].get("per_pad_added_removed"))
    # invariants of the added notes on the final notes
    from collections import defaultdict
    from chartgen.labels import PAD_LANE, Pad
    by = defaultdict(list)
    for n in a: by[n.tick].append(int(n.pad))
    dup = sum(len(v) != len(set(v)) for v in by.values())
    lane = sum(len({PAD_LANE[Pad(q)] for q in v}) != len(v) for v in by.values())
    hands = sum(sum(q != 0 for q in v) > 2 for v in by.values())
    rc = sum((5 in v and 7 in v) for v in by.values())
    print(f"  invariants after: duplicate (tick,pad) {dup}, two gems in one lane {lane}, >2 hand gems {hands}, ride+crash same tick {rc}")
    out[nm] = {"per15_green_before": hb.tolist(), "per15_green_after": ha.tolist(), "per15_blue_before": rb.tolist(), "per15_blue_after": ra.tolist(), "added": st["crash"]}
    if k.startswith("Blues"):
        for lo, hi in ((240, 285), (270, 285), (240, 270)):
            print(f"  Hook {lo//60}:{lo%60:02d}-{hi//60}:{hi%60:02d}: green before {int(((tb>=lo)&(tb<hi)).sum())} after {int(((ta>=lo)&(ta<hi)).sum())}; blue before {int(((cnt(b,5)>=lo)&(cnt(b,5)<hi)).sum())} after {int(((cnt(a,5)>=lo)&(cnt(a,5)<hi)).sum())}")
json.dump(out, open("/Volumes/maxone/chartgen/post/crash/testsongs_counts.json", "w"), indent=1, default=float)
