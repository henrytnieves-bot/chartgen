"""The user's three test songs (checkpoint B saved probabilities): crash notes per 15 s before / after, added times.
usage: hyst_songs.py [probe]   (probe: print the Hook 3:30-4:20 candidate table)"""
import sys, json
sys.path.insert(0, "experiments/post")
import numpy as np
from pathlib import Path
from chartgen import infer, post_crashrun as H
from chartgen.charts import parse_dot_chart
from chartgen.events import decode
from chartgen.post import Ctx
from chartgen.tempo import Grid, quantize
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
KEY = {"Blues_Traveler_-_Hoo": "Blues Traveler - Hook", "The_Cruel_Angel's_Th": "Evangelion Finally - A Cruel Angel's Thesis", "The_Mighty_Mighty_Bo": "The Mighty Mighty Bosstones - The Impression That I Get"}
def mmss(t): return f"{int(t // 60)}:{t % 60:05.2f}"
def song(k):
    z = np.load(f"/Volumes/maxone/chartgen/post/testsongs/{k}.npz"); P = z["PB"].astype(np.float32)
    ch = parse_dot_chart(Path(f"test_charts/out/{KEY[k]} (chartgen v3)/notes.chart"), "expert")
    grid = Grid(ch.tempo.beat_times(len(P) / 100.0 + 10), [], [])
    ctx = Ctx(probs=P, feats=z["feats"].astype(np.float32), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=TH)
    ev = decode(P, TH); ticks = quantize(ev.times, ev.pads, grid); base = infer.model_pnotes(ev, ticks, ctx)
    return P, ctx, base
def per15(notes, pad, end):
    tt = np.array([n.time for n in notes if int(n.pad) == pad]); nb = int(np.ceil(end / 15))
    return np.histogram(tt, bins=np.arange(0, nb * 15 + 1, 15))[0]
def report(params, tag, chain=infer.STAGES):
    res = {}
    for k in KEY:
        P, ctx, base = song(k); end = len(P) / 100.0
        b, _ = infer.postprocess(list(base), ctx, chain, log=lambda *_: None)
        if isinstance(params, str):  # plain lower g threshold
            th2 = TH.copy(); th2[7] = float(params[3:]); ev2 = decode(P, th2); tk2 = quantize(ev2.times, ev2.pads, ctx.grid); a = infer.model_pnotes(ev2, tk2, ctx)
        else:
            a = H.apply(list(base), ctx, params)
        a, _ = infer.postprocess(a, ctx, chain, log=lambda *_: None)
        bt = {(n.tick, int(n.pad)) for n in b}
        added = [n for n in a if int(n.pad) == 7 and (n.tick, 7) not in bt]
        removed = [n for n in b if (n.tick, int(n.pad)) not in {(m.tick, int(m.pad)) for m in a} and int(n.pad) in (3, 5)]
        hb, ha = per15(b, 7, end), per15(a, 7, end)
        r = {"green_before": int(hb.sum()), "green_after": int(ha.sum()), "per15_before": hb.tolist(), "per15_after": ha.tolist(), "added_times": [mmss(n.time) for n in added],
             "removed_hat_ride": [(mmss(n.time), "hat" if int(n.pad) == 3 else "ride") for n in removed],
             "added_first3min": [mmss(n.time) for n in added if n.time < 180]}
        res[KEY[k]] = r
        print(f"== {tag} | {KEY[k]}: green {r['green_before']} -> {r['green_after']}; added {len(added)}; removed hat/ride {len(removed)}")
        print("  per15 before->after: " + " ".join(f"{int(i*15//60)}:{int(i*15%60):02d}:{hb[i]}>{ha[i]}" for i in range(len(hb))))
        print("  added:", r["added_times"]); print("  hat/ride removed:", r["removed_hat_ride"]); print("  added in first 3 min:", r["added_first3min"])
    return res
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "probe":
        P, ctx, base = song("Blues_Traveler_-_Hoo")
        G = 7; C = np.array(sorted(n.time for n in base if int(n.pad) == G))
        print("charted crashes 3:30-4:30:", [mmss(x) for x in C if 210 <= x <= 270])
        from scipy.ndimage import maximum_filter1d
        pg = P[:, 7]; pk = np.flatnonzero((pg >= maximum_filter1d(pg, 5)) & (pg >= 0.15) & (pg < 0.45) & (np.arange(len(pg)) / 100 >= 215) & (np.arange(len(pg)) / 100 < 260))
        t = pk / 100; K, D, Pp, R = H.lattice_fit(t, C)
        nt = lambda pads: np.sort(np.array([n.time for n in base if int(n.pad) in pads]))
        for i, f in enumerate(pk):
            def has(T): return bool(np.abs(T - t[i]).min() <= 0.06)
            print(mmss(t[i]), f"p_g {pg[f]:.2f} p_y {P[f-2:f+3,3].max():.2f} k {K[i]} run {R[i]} period {Pp[i]:.2f} | hat {has(nt((3,)))} ride {has(nt((5,)))} sn {has(nt((1,)))} kick {has(nt((0,)))}")
    else:
        out = {"default (bare + runs)": report(H.PARAMS, "default"), "bare only": report(H.PARAMS_BARE, "bare only"),
               "plain g thr 0.30": report("thr0.30", "plain g thr 0.30"), "plain g thr 0.40": report("thr0.40", "plain g thr 0.40")}
        json.dump(out, open("/Volumes/maxone/chartgen/post/hyst/songs_default.json", "w"), indent=1)
