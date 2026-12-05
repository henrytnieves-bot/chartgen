"""Report-only val (31 songs) evaluation of the v4 chain (crash, ridefix, snare, streams, toms, play) vs the v3 chain
(snare, streams, play), checkpoints A and B. Beat grid = human chart's own beats. usage: integ2_eval.py [A B]"""
import sys, json, collections
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L
from common import Corpus
from chartgen import infer
from chartgen.events import Events, decode, class_counts, micro_f1, prf
from chartgen.labels import Pad
from chartgen.post import Ctx
from chartgen.tempo import quantize

OUT = L.POST / "integ2"; OUT.mkdir(parents=True, exist_ok=True)
CFGS = {"off": (), "v3": infer.STAGES_V3, "v4": infer.STAGES}
M_TOM = {6: 4}; M_ALL = {6: 4, 7: 5}
TOMS = (2, 4, 6)

def remap(ev, mp): return Events(np.asarray(ev.times, float), np.array([mp.get(int(x), int(x)) for x in ev.pads], np.int8))

def stacked(pairs):  # pairs (tick, pad) -> (stacked tom notes, tom notes)
    by = collections.defaultdict(int)
    for t, p in pairs:
        if int(p) in TOMS: by[t] += 1
    tot = sum(by.values()); return sum(v for v in by.values() if v >= 2), tot

def run(key):
    c = Corpus(); th = L.thresholds(key); holder = {}
    zero = lambda: dict(s=np.zeros((8, 3), np.int64), m=np.zeros((8, 3), np.int64), a=np.zeros((8, 3), np.int64), n=0,
                        st=[0, 0], stage=collections.defaultdict(collections.Counter))
    acc = {k: zero() for k in CFGS}; hs = [0, 0]; used = 0; skipped = []
    for s in c.val:
        m = s["md5"]; h = L.load_human(m, c.ref(s), s["len"])
        if h is None: skipped.append(m); continue
        probs = L.probs_for(key, m, lambda: c.song_feats(s), holder)
        grid = L.chart_grid(h); ref = c.ref(s)
        ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
        ev = decode(probs, th); ticks = quantize(ev.times, ev.pads, grid)
        base = infer.model_pnotes(ev, ticks, ctx); used += 1
        a_, b_ = stacked(list(zip(L.human_to_192(h).tolist(), h["pads"].tolist()))); hs[0] += a_; hs[1] += b_
        for name, stages in CFGS.items():
            a = acc[name]
            out, st = infer.postprocess(list(base), ctx, stages, log=lambda *_: None) if stages else (base, {})
            e = L.notes_to_events(out)
            a["s"] += class_counts(e, ref); a["m"] += class_counts(remap(e, M_TOM), remap(ref, M_TOM))
            a["a"] += class_counts(remap(e, M_ALL), remap(ref, M_ALL)); a["n"] += len(out)
            x, y = stacked([(n.tick, int(n.pad)) for n in out]); a["st"][0] += x; a["st"][1] += y
            for sn, d in st.items():
                for f in ("added", "removed"): a["stage"][sn][f] += d.get(f, 0)
                for pn, (ad, rm) in d.get("per_pad_added_removed", {}).items():
                    a["stage"][sn][f"add_{pn}"] += ad; a["stage"][sn][f"rem_{pn}"] += rm
    res = {"ckpt": key, "songs_used": used, "songs_total": len(c.val), "skipped": skipped,
           "human_stacked_tom_notes": hs, "human_stacked_share": round(hs[0] / max(1, hs[1]), 4), "configs": {}}
    for name, a in acc.items():
        res["configs"][name] = {"f1_strict": round(micro_f1(a["s"]), 5), "f1_lowtom_merged": round(micro_f1(a["m"]), 5),
            "f1_lowtom_bgcym_merged": round(micro_f1(a["a"]), 5), "notes": a["n"],
            "per_class_F1_strict": {Pad(i).name: round(prf(*a["s"][i])[2], 4) for i in range(8)},
            "per_class_PRF_strict": {Pad(i).name: [round(x, 4) for x in prf(*a["s"][i])] for i in range(8)},
            "stacked_tom_notes": a["st"], "stacked_share": round(a["st"][0] / max(1, a["st"][1]), 4),
            "stage_totals": {k: dict(v) for k, v in a["stage"].items()}}
    return res

if __name__ == "__main__":
    for key in (sys.argv[1:] or ["A", "B"]):
        r = run(key)
        (OUT / f"eval_{key}_val.json").write_text(json.dumps(r, indent=1))
        print(key, r["songs_used"], "/", r["songs_total"], "human", r["human_stacked_share"],
              {k: (v["f1_strict"], v["f1_lowtom_merged"], v["f1_lowtom_bgcym_merged"], v["stacked_share"]) for k, v in r["configs"].items()}, flush=True)
