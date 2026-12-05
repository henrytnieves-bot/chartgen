"""Step 4b (report-only): checkpoint B on MDB sep / ENST sep, decode vs decode + post_rescue (stage in isolation), saved probabilities.
Classifies every added note by the true label within 50 ms.  usage: uv run python experiments/post/rescue_eval_real.py [thr] [spacing]"""
import os, sys, json
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/post")
import numpy as np
from chartgen import post_rescue as PR
from chartgen.events import Events
from chartgen.labels import Pad
from chartgen.post import Ctx, PNote, NORMAL, sort_notes
from chartgen.tempo import Grid, quantize
import mdb, enst
from common import decode_fast
from ipilot_common import p_any
ED = json.load(open("/Volumes/maxone/chartgen/instruments/ifull/eval_full_s0.json")); TH = np.array(ED["thresholds"], np.float32)
Z = np.load("/Volumes/maxone/chartgen/instruments/ifull/probs_full_s0.npz")
thr = float(sys.argv[1]) if len(sys.argv) > 1 else None; spc = float(sys.argv[2]) if len(sys.argv) > 2 else None
def merge_tom(P): P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
def run_track(prefix, t):
    P = merge_tom(Z[f"{prefix}/{t.name}"].astype(np.float32)); ev = decode_fast(P, TH)
    grid = Grid(np.arange(0, len(P) / 100 / 0.5 + 8) * 0.5, [], [])
    ctx = Ctx(probs=P, feats=t.feats, drums_mono=None, grid=grid, thresholds=TH)
    ticks = quantize(ev.times, ev.pads, grid); best = {}
    for tk, tm, p in zip(ticks, ev.times, ev.pads): best.setdefault((int(tk), int(p)), float(tm))
    notes = sort_notes([PNote(tk, tm, Pad(p), 0.0, NORMAL) for (tk, p), tm in best.items()])
    res = PR.apply(list(notes), ctx, thr, spc); have = {(x.tick, int(x.pad)) for x in notes}
    new = [x for x in res if (x.tick, int(x.pad)) not in have]
    ev2 = Events(np.concatenate([ev.times, [x.time for x in new]]), np.concatenate([ev.pads, [int(x.pad) for x in new]]).astype(np.int8), None).sorted()
    return ev, ev2, new
def tp_counts(d):
    o = {}
    for k, v in d["per_class"].items():
        tp = round(v["r"] * v["n_ref"]) if v["n_ref"] else round(v["p"] * v["n_est"]); o[k] = np.array([tp, v["n_est"], v["n_ref"]])
    return o
def prf(tp, ne, nr):
    p = tp / ne if ne else 0.; r = tp / nr if nr else 0.; return p, r, (2 * p * r / (p + r) if p + r else 0.)
def agg(rows):
    t = {c: sum(r[c] for r in rows) for c in rows[0]}; out = {c: prf(*t[c]) for c in t}; out["F1"] = prf(*sum(t.values()))[2]; return out
def truth(src, lab):
    if src == "mdb":
        m = mdb.REQ.get(lab); o = mdb.OPT.get(lab)
        return {"crash": "crash", "ride": "ride", "hihat": "hi-hat"}.get(m) or ("hi-hat" if o == "hihat" else ("snare" if o == "snare" else ("other drum" if m else None)))
    if lab in ("c1", "c4"): return "c1/c4 (ride-or-crash)"
    m = enst.REQ.get(lab)
    return {"crash": "crash", "ride": "ride", "hihat": "hi-hat"}.get(m) or ("other drum" if m else ("other" if lab != "c1#ride" else None))
def run(src, trs, scorer):
    evb, eva = {}, {}; cls = {}
    for t in trs:
        b, a, new = run_track(f"{src}_sep", t); evb[t.name] = b; eva[t.name] = a
        lab = [str(x) for x in t.labels if not str(x).endswith("#ride")]; tm = np.array([x for x, l in zip(t.times, t.labels) if not str(l).endswith("#ride")], float)
        for x in new:
            c = "nothing"
            if len(tm):
                j = int(np.argmin(np.abs(tm - x.time)))
                if abs(tm[j] - x.time) <= 0.05: c = truth(src, lab[j]) or "nothing"
            cls[c] = cls.get(c, 0) + 1
    res = {"n_tracks": len(trs), "added_total": int(sum(cls.values())), "added_by_true_label_within_50ms": cls, "per_track_added": None}
    pt = {"before": [tp_counts(scorer(evb, [t])) for t in trs], "after": [tp_counts(scorer(eva, [t])) for t in trs]}
    full = {"before": scorer(evb, None), "after": scorer(eva, None)}
    for w in ("before", "after"):
        a = agg(pt[w]); res[w] = {c: [round(x, 4) for x in a[c]] for c in ("crash", "ride", "hihat")} | {"F1": round(a["F1"], 4), "pooled_scorer_F1": full[w]["f1"], "cym_1to1": full[w]["cym_1to1"]}
    rng = np.random.default_rng(1); n = len(trs); idx = rng.integers(0, n, (1000, n)); res["delta"] = {}
    for k, f in {"crash_P": lambda a: a["crash"][0], "crash_R": lambda a: a["crash"][1], "ride_P": lambda a: a["ride"][0], "hihat_R": lambda a: a["hihat"][1], "F1": lambda a: a["F1"]}.items():
        d0 = f(agg(pt["after"])) - f(agg(pt["before"])); bs = np.array([f(agg([pt["after"][i] for i in ix])) - f(agg([pt["before"][i] for i in ix])) for ix in idx])
        res["delta"][k] = [round(d0, 4), round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
    return res
if __name__ == "__main__":
    R = {}; mt = mdb.tracks("sep"); et = enst.tracks("sep")
    R["mdb_sep"] = run("mdb", mt, lambda ev, trs: mdb.score(ev, "sep", trs=trs))
    R["enst_sep_c1optional"] = run("enst", et, lambda ev, trs: enst.score(ev, "sep", trs=trs, c1="optional"))
    R["enst_sep_c1crash"] = run("enst", et, lambda ev, trs: enst.score(ev, "sep", trs=trs, c1="crash"))
    tag = f"_thr{thr}_sp{spc}" if thr is not None or spc is not None else ""
    json.dump(R, open(f"/Volumes/maxone/chartgen/post/rescue/real{tag}.json", "w"), indent=1, default=float)
    for k, v in R.items():
        print("==", k, v["n_tracks"], "tracks; added", v["added_total"], v["added_by_true_label_within_50ms"])
        for w in ("before", "after"): print("  ", w, {c: v[w][c] for c in ("crash", "ride", "hihat", "F1", "pooled_scorer_F1")}, v[w]["cym_1to1"])
        print("   delta [d, lo, hi]", v["delta"])
