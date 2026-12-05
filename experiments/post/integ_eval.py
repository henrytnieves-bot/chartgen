"""Full-pipeline evaluation on the 31 val songs (report-only), checkpoints A and B.
Beat grid = the human chart's own beats (streams_lib.chart_grid), as the stage agents did; no audio beat tracker.
Configs: off, each stage alone, all (infer.postprocess).  usage: integ_eval.py [A B]"""
import sys, json, collections
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L
from common import Corpus
from chartgen import infer, post_play as PP, post_streams as PS
from chartgen.events import decode, class_counts, micro_f1, prf, playability_violations
from chartgen.labels import Pad
from chartgen.post import Ctx, GHOST
from chartgen.tempo import RES, quantize
import re

OUT = L.POST / "integ"; OUT.mkdir(parents=True, exist_ok=True)
CFGS = {"off": (), "snare": ("snare",), "streams": ("streams",), "play": ("play",), "all": infer.STAGES}

def holes(ticks_pads):
    by = collections.defaultdict(set)
    for t, p in ticks_pads: by[t].add(int(p))
    out = {}
    for pad in PS.CYM_PADS:
        tk = np.array(sorted({t for t, p in ticks_pads if p == int(pad)}))
        hs, nrun, _ = PS.find_holes(tk, RES, 4) if len(tk) >= 8 else ([], 0, None)
        free = sum(PS._occupant_at(by, h.tick, int(pad), max(1.0, 0.03 * h.d)) in ("nothing", "kick") for h in hs)
        out[pad.name] = [len(hs), nrun + len(hs), free]
    return out

def run(key):
    c = Corpus(); th = L.thresholds(key); holder = {}
    acc = {k: dict(cc=np.zeros((8, 3), np.int64), n=0, ghost=0, viol=collections.Counter(), iv=collections.Counter(),
                   holes=collections.defaultdict(lambda: [0, 0, 0]), stage=collections.defaultdict(collections.Counter),
                   pad_add=collections.Counter(), pad_rem=collections.Counter(), rem_song=[]) for k in CFGS}
    human_holes = collections.defaultdict(lambda: [0, 0, 0]); used = 0; skipped = []
    for s in c.val:
        m = s["md5"]; h = L.load_human(m, c.ref(s), s["len"])
        if h is None: skipped.append(m); continue
        probs = L.probs_for(key, m, lambda: c.song_feats(s), holder)
        grid = L.chart_grid(h); ref = c.ref(s)
        ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
        ev = decode(probs, th); ticks = quantize(ev.times, ev.pads, grid)
        base = infer.model_pnotes(ev, ticks, ctx)
        used += 1
        hh = holes(list(zip(L.human_to_192(h).tolist(), h["pads"].tolist())))
        for k, v in hh.items():
            for i in range(3): human_holes[k][i] += v[i]
        for name, stages in CFGS.items():
            a = acc[name]
            out, st = infer.postprocess(list(base), ctx, stages, log=lambda *_: None) if stages else (base, {})
            a["cc"] += class_counts(L.notes_to_events(out), ref); a["n"] += len(out)
            a["ghost"] += sum(n.dyn == GHOST for n in out); a["rem_song"].append(len(base) - len(out))
            for ns, V, I in ((out, a["viol"], a["iv"]),):
                for k, v in PP._violation_counts(ns, PP._times(ns, ctx), PP.LIMITS).items(): V[k] += v
                tt = np.array([n.time for n in ns]); pp = np.array([int(n.pad) for n in ns], np.int8)
                for k, v in playability_violations(L.notes_to_events(ns)).items(): I[k] += v
            for k, v in holes([(n.tick, int(n.pad)) for n in out]).items():
                for i in range(3): a["holes"][k][i] += v[i]
            for sn, d in st.items():
                for f in ("added", "removed", "ghost_marked"): a["stage"][sn][f] += d.get(f, 0)
                for pn, (ad, rm) in d.get("per_pad_added_removed", {}).items():
                    a["stage"][sn][f"add_{pn}"] += ad; a["stage"][sn][f"rem_{pn}"] += rm
    res = {"ckpt": key, "songs_used": used, "songs_total": len(c.val), "skipped_no_human_chart": skipped,
           "human_holes[holes,slots,free]": dict(human_holes), "configs": {}}
    for name, a in acc.items():
        pc = {Pad(i).name: [round(x, 4) for x in prf(*a["cc"][i])] for i in range(8)}
        res["configs"][name] = {"micro_f1": round(micro_f1(a["cc"]), 5), "per_class_PRF": pc, "notes": a["n"],
            "ghost_notes": a["ghost"], "viol_per_1000": {k: round(1000 * v / a["n"], 3) for k, v in a["viol"].items()},
            "viol_counts": dict(a["viol"]), "events_playability_per_1000": {k: round(1000 * v / a["n"], 3) for k, v in a["iv"].items()},
            "holes[holes,slots,free]": dict(a["holes"]), "stage_totals": {k: dict(v) for k, v in a["stage"].items()},
            "removed_per_song_max": int(max(a["rem_song"]))}
    return res

if __name__ == "__main__":
    for key in (sys.argv[1:] or ["A", "B"]):
        r = run(key)
        (OUT / f"eval_{key}_val.json").write_text(json.dumps(r, indent=1))
        print(key, r["songs_used"], "/", r["songs_total"], {k: v["micro_f1"] for k, v in r["configs"].items()}, flush=True)
