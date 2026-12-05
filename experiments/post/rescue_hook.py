"""Step 4c: the three user test songs (checkpoint B saved probabilities): crash notes per 15 s before / after post_rescue; Hook bridge events.
usage: uv run python experiments/post/rescue_hook.py   -> /Volumes/maxone/chartgen/post/rescue/hook.json"""
import sys, json; sys.path.insert(0, "experiments/post")
import numpy as np
from pathlib import Path
from chartgen import infer, post_rescue as PR, rescue_feats as RF
from chartgen.charts import parse_dot_chart
from chartgen.events import decode
from chartgen.post import Ctx
from chartgen.tempo import Grid, quantize
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
KEY = {"Blues_Traveler_-_Hoo": "Blues Traveler - Hook", "The_Cruel_Angel's_Th": "Evangelion Finally - A Cruel Angel's Thesis", "The_Mighty_Mighty_Bo": "The Mighty Mighty Bosstones - The Impression That I Get"}
EVENTS = [211.45, 213.57, 219.36, 229.50, 236.71, 242.29, 245.35, 246.79, 248.24, 249.66, 251.10, 253.54, 138.00, 82.20, 91.62]  # 3:31.45 ... 4:13.54 bridge, then 2:18.00 1:22.20 1:31.62
fmt = lambda t: f"{int(t // 60)}:{t % 60:05.2f}"
out = {}
for k, nm in KEY.items():
    z = np.load(f"/Volumes/maxone/chartgen/post/testsongs/{k}.npz"); P = z["PB"].astype(np.float32); F = z["feats"].astype(np.float32)
    ch = parse_dot_chart(Path(f"test_charts/out/{nm} (chartgen v3)/notes.chart"), "expert")
    end = len(P) / 100.0; grid = Grid(ch.tempo.beat_times(end + 10), [], [])
    ctx = Ctx(probs=P, feats=F, drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=TH)
    ev = decode(P, TH); base = infer.model_pnotes(ev, quantize(ev.times, ev.pads, grid), ctx)
    b, _ = infer.postprocess(list(base), ctx, infer.STAGES, log=lambda *_: None)
    bkeys = {(n.tick, int(n.pad)) for n in b}
    nb = int(np.ceil(end / 15)); bins = np.arange(0, nb * 15 + 1, 15)
    green = lambda ns: np.array([n.time for n in ns if int(n.pad) == 7])
    hb = np.histogram(green(b), bins=bins)[0]
    res = {"n_notes_before": len(b), "green_before": int(hb.sum()), "per15_before": hb.tolist(), "cfg": {}}
    print(f"== {nm}: {len(b)} notes, green before {int(hb.sum())} of which per 15 s: " + " ".join(f"{fmt(i*15)[:-3]}:{hb[i]}" for i in range(nb)))
    fr = RF.onsets(F); sc = PR.scores(F, fr)
    for thr in (0.24, 0.15, 0.10, 0.05):
        PR.THR = thr
        a, st = infer.postprocess(list(base), ctx, ("rescue",) + infer.STAGES, log=lambda *_: None)
        new = sorted(n.time for n in a if (n.tick, int(n.pad)) not in bkeys)
        ha = np.histogram(green(a), bins=bins)[0]
        res["cfg"][str(thr)] = {"added": len(new), "added_times": [round(t, 2) for t in new], "green_after": int(ha.sum()), "per15_after": ha.tolist()}
        print(f"  thr {thr}: added {len(new)}; green after {int(ha.sum())}; added times: " + (" ".join(fmt(t) for t in new) if len(new) <= 40 else f"{len(new)} (see json)"))
    if k.startswith("Blues"):
        PR.THR = 0.24
        rows = []
        for t in EVENTS:
            j = int(np.argmin(np.abs(fr / 100 - t))); d = fr[j] / 100 - t
            pg = float(P[max(0, int(t * 100) - 4):int(t * 100) + 5, 7].max()); pb = float(P[max(0, int(t * 100) - 4):int(t * 100) + 5, 5].max()); py = float(P[max(0, int(t * 100) - 4):int(t * 100) + 5, 3].max())
            rows.append(dict(t=t, nearest_onset_dt=round(float(d), 3), score=round(float(sc[j]), 3), rank_of_score=round(float((sc < sc[j]).mean()), 3), p_g=round(pg, 2), p_b=round(pb, 2), p_y=round(py, 2)))
            print(f"   event {fmt(t)}: nearest spectral onset {d*1000:+.0f} ms, rule score {sc[j]:.3f} (percentile among this song's onsets {100*(sc < sc[j]).mean():.1f}); p_g {pg:.2f} p_b {pb:.2f} p_y {py:.2f}")
        res["events"] = rows
        for thr in ("0.24", "0.15", "0.1", "0.05"):
            at = np.array(res["cfg"][thr]["added_times"]); hit = [fmt(t) for t in EVENTS if len(at) and np.abs(at - t).min() <= 0.1]
            res["cfg"][thr]["listed_events_rescued"] = hit; print("   listed events rescued (within 100 ms) at thr", thr, ":", hit)
        T = np.array(res["cfg"]["0.24"]["added_times"]); br = (lambda ns, lo, hi: int(((ns >= lo) & (ns < hi)).sum()))
        gb = green(b)
        print("   bridge 3:30-4:15 green notes before", br(gb, 210, 255))
    out[nm] = res
json.dump(out, open("/Volumes/maxone/chartgen/post/rescue/hook.json", "w"), indent=1)
