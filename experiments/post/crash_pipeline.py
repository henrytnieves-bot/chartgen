"""Full post-processing chain with and without the crash stage (checkpoint B, chart's own beat grid). usage: crash_pipeline.py <split>"""
import sys, json, collections; sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L, streams_data as D
from common import Corpus
from chartgen import infer
from chartgen.events import decode, class_counts, micro_f1, prf
from chartgen.post import Ctx
from chartgen.tempo import quantize
from crash_eval_lib import remap, MERGE
import kit

CFGS = {"off": (), "current (snare,streams,play)": infer.STAGES, "crash only": ("crash",),
        "crash,snare,streams,play": ("crash", "snare", "streams", "play"),
        "snare,crash,streams,play": ("snare", "crash", "streams", "play"),
        "snare,streams,crash,play": ("snare", "streams", "crash", "play"),
        "snare,streams,play,crash": ("snare", "streams", "play", "crash")}
def run(split):
    c = Corpus(); d = {s["md5"]: s for s in c.songs}
    songs = [s for s in c.val] if split == "val" else [d[s.md5] for s in kit.songs(split)]
    th = L.thresholds("B"); acc = {k: [np.zeros((8, 3), np.int64), np.zeros((8, 3), np.int64), 0, 0] for k in CFGS}; used = 0
    for s in songs:
        m = s["md5"]; h = L.load_human(m, c.ref(s), s["len"]); p = L.POST / "probs" / "B" / f"{m}.npy"
        if h is None or not p.exists(): continue
        probs = np.load(p).astype(np.float32); grid = L.chart_grid(h); ref = c.ref(s); used += 1
        ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
        ev = decode(probs, th); ticks = quantize(ev.times, ev.pads, grid); base = infer.model_pnotes(ev, ticks, ctx)
        for name, st in CFGS.items():
            out, _ = infer.postprocess(list(base), ctx, st, log=lambda *_: None) if st else (base, {})
            e = L.notes_to_events(out); a = acc[name]
            a[0] += class_counts(e, ref); a[1] += class_counts(remap(e, MERGE), remap(ref, MERGE)); a[2] += len(out); a[3] += sum(int(n.pad) == 7 for n in out)
    res = {"split": split, "songs_used": used, "songs_total": len(songs)}
    for name, (s_, m_, n, ncr) in acc.items():
        res[name] = {"f1_merged": round(micro_f1(m_), 5), "f1_strict": round(micro_f1(s_), 5), "notes": n, "green_cym_notes": ncr,
                     "cym_bg_PRF": [round(x, 4) for x in prf(*m_[5])], "crash_strict_PRF": [round(x, 3) for x in prf(*s_[7])], "ride_strict_PRF": [round(x, 3) for x in prf(*s_[5])]}
        print(f"{name:28s} merged {res[name]['f1_merged']:.5f} strict {res[name]['f1_strict']:.5f} cym(b|g) {res[name]['cym_bg_PRF']} notes {n} green {ncr}", flush=True)
    return res
if __name__ == "__main__":
    r = run(sys.argv[1]); json.dump(r, open(f"/Volumes/maxone/chartgen/post/crash/pipeline_{sys.argv[1]}.json", "w"), indent=1)
