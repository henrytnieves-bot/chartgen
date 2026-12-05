"""Independent before/after of post_rescue on MDB sep / ENST sep with saved probs of checkpoint B (own decode: chartgen.events.decode)."""
import os, sys, json
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/post"); sys.path.insert(0, "src")
import numpy as np
from chartgen import post_rescue as PR
from chartgen.events import Events, decode
from chartgen.labels import Pad
from chartgen.post import Ctx, PNote, NORMAL, sort_notes
from chartgen.tempo import Grid, quantize
import mdb, enst
from ipilot_common import p_any
TH = np.array(json.load(open("/Volumes/maxone/chartgen/instruments/ifull/eval_full_s0.json"))["thresholds"], np.float32)
Z = np.load("/Volumes/maxone/chartgen/instruments/ifull/probs_full_s0.npz")
def merge_tom(P): P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
def run_track(prefix, t, thr):
    P = merge_tom(Z[f"{prefix}/{t.name}"].astype(np.float32)); ev = decode(P, TH)
    grid = Grid(np.arange(0, len(P) / 100 / 0.5 + 8) * 0.5, [], [])
    ctx = Ctx(probs=P, feats=t.feats, drums_mono=None, grid=grid, thresholds=TH)
    ticks = quantize(ev.times, ev.pads, grid); best = {}
    for tk, tm, p in zip(ticks, ev.times, ev.pads): best.setdefault((int(tk), int(p)), float(tm))
    notes = sort_notes([PNote(tk, tm, Pad(p), 0.0, NORMAL) for (tk, p), tm in best.items()])
    res = PR.apply(list(notes), ctx, thr); res2 = PR.apply(list(notes), ctx, thr); assert res == res2
    have = {(x.tick, int(x.pad)) for x in notes}; new = [x for x in res if (x.tick, int(x.pad)) not in have]
    return Events(np.array([x.time for x in notes]), np.array([int(x.pad) for x in notes], np.int8)), new
def tpc(d):
    o = {}
    for k, v in d["per_class"].items():
        tp = round(v["r"] * v["n_ref"]) if v["n_ref"] else round(v["p"] * v["n_est"]); o[k] = np.array([tp, v["n_est"], v["n_ref"]])
    return o
def prf(tp, ne, nr):
    p = tp / ne if ne else 0.; r = tp / nr if nr else 0.; return p, r, (2 * p * r / (p + r) if p + r else 0.)
def agg(rows):
    t = {c: sum(r[c] for r in rows) for c in rows[0]}; o = {c: prf(*t[c]) for c in t}; o["F1"] = prf(*sum(t.values()))[2]; return o
def truth(src, lab):
    if src == "mdb":
        m = mdb.REQ.get(lab); o = mdb.OPT.get(lab)
        return {"crash": "crash", "ride": "ride", "hihat": "hi-hat"}.get(m) or ("hi-hat" if o == "hihat" else ("other drum" if m else None))
    if lab in ("c1", "c4"): return "c1/c4 ambiguous"
    m = enst.REQ.get(lab)
    return {"crash": "crash", "ride": "ride", "hihat": "hi-hat"}.get(m) or ("other drum" if m else None)
def run(src, trs, scorer, thr):
    evb, eva, cls = {}, {}, {}
    for t in trs:
        b, new = run_track(f"{src}_sep", t, thr); evb[t.name] = b
        eva[t.name] = Events(np.concatenate([b.times, [x.time for x in new]]), np.concatenate([b.pads, [int(x.pad) for x in new]]).astype(np.int8)).sorted()
        tm = np.array([x for x, l in zip(t.times, t.labels) if not str(l).endswith("#ride")], float); lab = [str(l) for l in t.labels if not str(l).endswith("#ride")]
        for x in new:
            c = "nothing"
            if len(tm):
                j = int(np.argmin(np.abs(tm - x.time)))
                if abs(tm[j] - x.time) <= 0.05: c = truth(src, lab[j]) or "nothing"
            cls[c] = cls.get(c, 0) + 1
    B = [tpc(scorer(evb, [t])) for t in trs]; A = [tpc(scorer(eva, [t])) for t in trs]
    r = {"n_tracks": len(trs), "added": cls}
    for nm, X in (("before", B), ("after", A)):
        a = agg(X); r[nm] = {c: [round(x, 4) for x in a[c]] for c in ("crash", "ride", "hihat")} | {"F1": round(a["F1"], 4)}
    rng = np.random.default_rng(7); n = len(trs); idx = rng.integers(0, n, (1000, n)); r["delta"] = {}
    for k, f in {"crash_P": lambda a: a["crash"][0], "crash_R": lambda a: a["crash"][1], "ride_P": lambda a: a["ride"][0], "F1": lambda a: a["F1"]}.items():
        d0 = f(agg(A)) - f(agg(B)); bs = [f(agg([A[i] for i in ix])) - f(agg([B[i] for i in ix])) for ix in idx]
        r["delta"][k] = [round(d0, 5), round(float(np.percentile(bs, 2.5)), 5), round(float(np.percentile(bs, 97.5)), 5)]
    return r
if __name__ == "__main__":
    out = {}; mt = mdb.tracks("sep"); et = enst.tracks("sep")
    for thr in (0.24, 0.15, 0.08):
        out[str(thr)] = {"mdb": run("mdb", mt, lambda ev, trs: mdb.score(ev, "sep", trs=trs), thr), "enst": run("enst", et, lambda ev, trs: enst.score(ev, "sep", trs=trs, c1="optional"), thr)}
        print(thr, json.dumps(out[str(thr)]), flush=True)
    json.dump(out, open("/Volumes/maxone/chartgen/post/rescue/vfy3_real.json", "w"), indent=1, default=float)
