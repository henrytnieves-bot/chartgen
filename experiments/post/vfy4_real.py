"""(vfy4: crashrun stage, PARAMS and PARAMS_BARE; added crashes classified by true label) Independent rebuild of MDB/ENST crash-stage before/after numbers (B, saved probs) + paired bootstrap over tracks. Report-only."""
import os, sys, json
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/post")
import numpy as np
from chartgen import post_crashrun as PC
from chartgen.events import Events
from chartgen.labels import Pad
from chartgen.post import Ctx, PNote, NORMAL, sort_notes
from chartgen.tempo import Grid, quantize
import mdb, enst
from common import decode_fast
from ipilot_common import p_any
ED = json.load(open("/Volumes/maxone/chartgen/instruments/ifull/eval_full_s0.json")); TH = np.array(ED["thresholds"], np.float32)
Z = np.load("/Volumes/maxone/chartgen/instruments/ifull/probs_full_s0.npz")
def merge_tom(P): P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
PARAMS = None
WHICH = None
def stage_events(prefix, n):
    P = merge_tom(Z[f"{prefix}/{n}"].astype(np.float32)); ev = decode_fast(P, TH)
    grid = Grid(np.arange(0, len(P)/100/0.5 + 8)*0.5, [], [])
    ctx = Ctx(probs=P, feats=None, drums_mono=None, grid=grid, thresholds=TH)
    ticks = quantize(ev.times, ev.pads, grid); best = {}
    for t, tm, p in zip(ticks, ev.times, ev.pads): best.setdefault((int(t), int(p)), float(tm))
    notes = sort_notes([PNote(t, tm, Pad(p), 0.0, NORMAL) for (t, p), tm in best.items()])
    res = PC.apply(list(notes), ctx, PARAMS); have = {(x.tick, int(x.pad)) for x in notes}
    new = [x for x in res if (x.tick, int(x.pad)) not in have]
    ev2 = Events(np.concatenate([ev.times, [x.time for x in new]]), np.concatenate([ev.pads, [int(x.pad) for x in new]]).astype(np.int8), None).sorted()
    return ev, ev2, new
def tp_counts(d):
    o = {}
    for k, v in d["per_class"].items():
        tp = round(v["r"]*v["n_ref"]) if v["n_ref"] else round(v["p"]*v["n_est"])
        o[k] = np.array([tp, v["n_est"], v["n_ref"]])
    return o
def prf(tp, ne, nr):
    p = tp/ne if ne else 0.; r = tp/nr if nr else 0.; return p, r, (2*p*r/(p+r) if p+r else 0.)
def agg(rows):  # rows: list of dict class->[tp,ne,nr]
    t = {c: sum(r[c] for r in rows) for c in rows[0]}
    out = {c: prf(*t[c]) for c in t}; out["F1"] = prf(*sum(t.values()))[2]; return out
def run(name, prefix, trs, scorer):
    evb, eva, added = {}, {}, {"n": 0, "crash": 0, "ride": 0}
    for t in trs:
        b, a, new = stage_events(prefix, t.name); evb[t.name] = b; eva[t.name] = a
        added["n"] += len(new); added["crash"] += sum(int(x.pad) == 7 for x in new); added["ride"] += sum(int(x.pad) == 5 for x in new)
    full = {"before": scorer(evb, None), "after": scorer(eva, None)}
    pt = {"before": [tp_counts(scorer(evb, [t])) for t in trs], "after": [tp_counts(scorer(eva, [t])) for t in trs]}
    # sanity: per-track sum equals pooled
    for w in ("before", "after"):
        s = {c: sum(r[c] for r in pt[w]) for c in pt[w][0]}
        assert all(s[c][2] == full[w]["per_class"][c]["n_ref"] and s[c][1] == full[w]["per_class"][c]["n_est"] for c in s), (name, w)
    rng = np.random.default_rng(1); n = len(trs); idx = rng.integers(0, n, (1000, n))
    out = {"n_tracks": n, "added": added}
    for w in ("before", "after"):
        a = agg(pt[w]); out[w] = {k: [round(x, 4) for x in v] if isinstance(v, tuple) else round(v, 4) for k, v in a.items() if k in ("crash", "ride", "hihat", "F1")}
        out[w]["pooled_scorer_F1"] = full[w]["f1"]; out[w]["cym_1to1"] = full[w]["cym_1to1"]
    keys = {"crash_P": lambda a: a["crash"][0], "crash_R": lambda a: a["crash"][1], "ride_P": lambda a: a["ride"][0], "ride_R": lambda a: a["ride"][1],
            "hihat_R": lambda a: a["hihat"][1], "F1": lambda a: a["F1"]}
    out["delta"] = {}
    for k, f in keys.items():
        d0 = f(agg(pt["after"])) - f(agg(pt["before"]))
        bs = np.array([f(agg([pt["after"][i] for i in ix])) - f(agg([pt["before"][i] for i in ix])) for ix in idx])
        out["delta"][k] = [round(d0, 4), round(np.percentile(bs, 2.5), 4), round(np.percentile(bs, 97.5), 4)]
    return out
if __name__ == "__main__":
    import hyst_real_lib as HL
    R = {}
    mt = mdb.tracks("sep"); et = enst.tracks("sep")
    for pn, pv in (("PARAMS", PC.PARAMS), ("BARE", PC.PARAMS_BARE)):
        PARAMS = pv
        R[pn] = {}
        for nm, prefix, trs, sc, wh in (("mdb_sep", "mdb_sep", mt, lambda ev, t: mdb.score(ev, "sep", trs=t), "mdb"),
                                        ("enst_sep_c1optional", "enst_sep", et, lambda ev, t: enst.score(ev, "sep", trs=t, c1="optional"), "enst")):
            R[pn][nm] = run(nm, prefix, trs, sc)
            # where do the added crashes land / what got replaced
            added = []; rep = {"hat": 0, "ride": 0}
            for t in trs:
                b, a, new = stage_events(prefix, t.name)
                added += [(t, x.time) for x in new if int(x.pad) == 7]
            R[pn][nm]["added_land"] = HL.classify_added(added, wh)
    os.makedirs("/Volumes/maxone/chartgen/post/vfy4", exist_ok=True)
    json.dump(R, open("/Volumes/maxone/chartgen/post/vfy4/real.json", "w"), indent=1, default=float)
    for pn, d in R.items():
        for k, v in d.items():
            print("==", pn, k, v["n_tracks"], "tracks added", v["added"], "land", v["added_land"])
            for w in ("before", "after"): print("  ", w, {c: v[w][c] for c in ("crash", "ride", "hihat", "F1", "pooled_scorer_F1")})
            print("   delta [d, lo, hi]", v["delta"])
