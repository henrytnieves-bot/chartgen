"""Step 4a: human-chart evaluation of post_rescue on tune_small / holdout_small / val (report-only), checkpoint B cached probabilities, on each
song's own chart grid.  before = infer.STAGES, after = ("rescue",) + infer.STAGES, at thresholds 0.15 / 0.24 (module default) / 0.30.
usage: CHARTGEN_CACHE=... uv run python experiments/post/rescue_eval_chart.py <split>   -> /Volumes/maxone/chartgen/post/rescue/chart_<split>.json"""
import os, sys, json, time
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L
from common import Corpus
from crash_data import load
from chartgen import infer, post_rescue as PR
from chartgen.events import Events, class_counts, micro_f1, prf
from chartgen.post import Ctx
from chartgen.tempo import Grid

M_ALL = {6: 4, 7: 5}
def remap(ev, mp): return Events(np.asarray(ev.times, float), np.array([mp.get(int(x), int(x)) for x in ev.pads], np.int8))
def near(sorted_t, t, w=0.05):
    return len(sorted_t) > 0 and bool(np.abs(sorted_t - t).min() <= w)
def main(split):
    c = Corpus(); d = {s["md5"]: s for s in c.songs}; bs = load(split)
    cfgs = {"before": None, "thr0.15": 0.15, "thr0.24": 0.24, "thr0.30": 0.30}
    acc = {k: dict(s=np.zeros((8, 3), np.int64), m=np.zeros((8, 3), np.int64), n=0, add=0, ok_bg=0, ok_g=0, yel=0, none_=0, other=0, songs_with=0) for k in cfgs}
    per_song = {k: [] for k in cfgs}
    t0 = time.time()
    for i, b in enumerate(bs):
        s = d[b["md5"]]; probs = b["probs"].astype(np.float32); th = b["th"]; grid = Grid(b["knots"], [], [])
        base = L.model_notes(probs, th, grid)
        ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
        ref = Events(b["htimes"], b["hpads"]); ht, hp = np.asarray(b["htimes"], float), np.asarray(b["hpads"])
        t_bg, t_g, t_y, t_any = np.sort(ht[np.isin(hp, [5, 7])]), np.sort(ht[hp == 7]), np.sort(ht[hp == 3]), np.sort(ht[np.isin(hp, [3, 5, 7])])
        before = None
        for k, thr in cfgs.items():
            PR.THR = thr if thr is not None else PR.THR
            out, _ = infer.postprocess(list(base), ctx, (infer.STAGES if thr is None else ("rescue",) + infer.STAGES), log=lambda *_: None)
            e = L.notes_to_events(out); a = acc[k]
            a["s"] += class_counts(e, ref); a["m"] += class_counts(remap(e, M_ALL), remap(ref, M_ALL)); a["n"] += len(out)
            if thr is None: before = {(n.tick, int(n.pad)) for n in out}; per_song[k].append(0); continue
            new = [n for n in out if (n.tick, int(n.pad)) not in before]
            a["add"] += len(new); per_song[k].append(len(new)); a["songs_with"] += bool(new)
            for n in new:
                if near(t_g, n.time): a["ok_g"] += 1
                if near(t_bg, n.time): a["ok_bg"] += 1
                elif near(t_y, n.time): a["yel"] += 1
                elif not near(t_any, n.time): a["none_"] += 1
                else: a["other"] += 1
        if i % 25 == 0: print(split, i, "/", len(bs), round(time.time() - t0), "s", flush=True)
    res = {"split": split, "songs": len(bs), "configs": {}}
    for k, a in acc.items():
        r = {"f1_strict": round(micro_f1(a["s"]), 5), "f1_bg_merged": round(micro_f1(a["m"]), 5), "notes_total": a["n"],
             "crash_PRF_strict": [round(x, 4) for x in prf(*a["s"][7])], "ride_PRF_strict": [round(x, 4) for x in prf(*a["s"][5])], "yhat_PRF_strict": [round(x, 4) for x in prf(*a["s"][3])],
             "bg_merged_PRF": [round(x, 4) for x in prf(*a["m"][5])]}
        if k != "before":
            r |= {"added": a["add"], "added_per_song": round(a["add"] / len(bs), 3), "songs_with_added": a["songs_with"],
                  "added_correct_bg_within_50ms": a["ok_bg"], "added_correct_green_strict_within_50ms": a["ok_g"], "added_on_human_yellow_only": a["yel"], "added_on_nothing": a["none_"], "added_other_hit": a["other"],
                  "precision_bg": round(a["ok_bg"] / a["add"], 3) if a["add"] else None, "precision_green_strict": round(a["ok_g"] / a["add"], 3) if a["add"] else None}
        res["configs"][k] = r
    json.dump(res, open(f"/Volumes/maxone/chartgen/post/rescue/chart_{split}.json", "w"), indent=1)
    for k, r in res["configs"].items(): print(split, k, json.dumps(r))
if __name__ == "__main__":
    main(sys.argv[1])
