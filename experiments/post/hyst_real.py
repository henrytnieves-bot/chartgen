"""Step 3b / 4, report-only: real recordings (ENST sep with c1 optional, MDB sep), checkpoint B (ifull full_s0) saved probabilities and thresholds,
before / after the crashrun stage and the plain lower g_cym threshold.  Stage in isolation (decoded events + the stage's changes).
-> /Volumes/maxone/chartgen/post/hyst/real_results.json"""
import os, sys, json
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from chartgen import post_crashrun as H
from chartgen.events import Events
from chartgen.labels import Pad
from chartgen.post import Ctx, PNote, NORMAL, sort_notes
from chartgen.tempo import Grid, quantize
import mdb, enst
from common import decode_fast
from ipilot_common import p_any
from hyst_real_lib import classify_added

ED = json.load(open("/Volumes/maxone/chartgen/instruments/ifull/eval_full_s0.json"))
TH = np.array(ED["thresholds"], np.float32)
Z = np.load("/Volumes/maxone/chartgen/instruments/ifull/probs_full_s0.npz")
def merge_tom(P):
    P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P

def notes_of(ev, grid):
    ticks = quantize(ev.times, ev.pads, grid); best = {}
    for t, tm, p in zip(ticks, ev.times, ev.pads): best.setdefault((int(t), int(p)), float(tm))
    return sort_notes([PNote(t, tm, Pad(p), 0.0, NORMAL) for (t, p), tm in best.items()]), {(int(t), int(p)): None for t, p in zip(ticks, ev.pads)}, ticks

def run(params, th_low, prefix, trs, c1=None):
    out = {}; added = []; rep = {"hat": 0, "ride": 0}
    th = TH.copy()
    if th_low is not None: th[7] = th_low
    for tr in trs:
        P = merge_tom(Z[f"{prefix}/{tr.name}"].astype(np.float32))
        ev = decode_fast(P, th)
        if params is None:
            out[tr.name] = ev; continue
        grid = Grid(np.arange(0, len(P) / 100 / 0.5 + 8) * 0.5, [], [])
        ctx = Ctx(probs=P, feats=None, drums_mono=None, grid=grid, thresholds=th)
        notes, _, ticks = notes_of(ev, grid)
        res = H.apply(list(notes), ctx, params)
        have = {(x.tick, int(x.pad)) for x in notes}; now = {(x.tick, int(x.pad)) for x in res}
        new = [x for x in res if (x.tick, int(x.pad)) not in have]; gone = have - now
        keep = np.array([(int(t), int(p)) not in gone for t, p in zip(ticks, ev.pads)], bool)
        for k in gone: rep["hat" if k[1] == 3 else "ride"] += 1
        added += [(tr, x.time) for x in new]
        out[tr.name] = Events(np.concatenate([ev.times[keep], [x.time for x in new]]), np.concatenate([ev.pads[keep], [7] * len(new)]).astype(np.int8), None).sorted()
    return out, added, rep

def fmt(r):
    pc = r["per_class"]; c1 = np.array(r["cym_1to1"])
    return {"crash_PRF": (pc["crash"]["p"], pc["crash"]["r"], pc["crash"]["f1"]), "ride_PR": (pc["ride"]["p"], pc["ride"]["r"]), "hihat_PR": (pc["hihat"]["p"], pc["hihat"]["r"]),
            "F1": r["f1"], "n_est_crash": pc["crash"]["n_est"], "n_ref_crash": pc["crash"]["n_ref"], "cym_1to1": r["cym_1to1"]}

if __name__ == "__main__":
    mt = mdb.tracks("sep"); et = enst.tracks("sep")
    CFG = {"off": (None, None), "crashrun (bare only)": (H.PARAMS_BARE, None), "crashrun (default: bare + runs)": (H.PARAMS, None), "plain g thr 0.30": (None, 0.30), "plain g thr 0.40": (None, 0.40)}
    res = {}
    for nm, (params, tl) in CFG.items():
        # plain-threshold variants are decoded with a lower g threshold only
        evm, am, rm = run(params, tl, "mdb_sep", mt); eve, ae, re_ = run(params, tl, "enst_sep", et)
        if params is None and tl is not None:  # added crashes of a plain threshold = decoded crashes absent from the base decode
            def diff(prefix, trs):
                a = []
                for tr in trs:
                    P = merge_tom(Z[f"{prefix}/{tr.name}"].astype(np.float32))
                    b0 = decode_fast(P, TH); b1 = decode_fast(P, np.array([*TH[:7], tl], np.float32))
                    s0 = set(np.round(b0.times[b0.pads == 7], 3)); a += [(tr, t) for t in b1.times[b1.pads == 7] if round(float(t), 3) not in s0]
                return a
            am, ae = diff("mdb_sep", mt), diff("enst_sep", et)
        r = {"mdb_sep": fmt(mdb.score(evm, "sep")), "enst_sep_c1optional": fmt(enst.score(eve, "sep", c1="optional")),
             "added_mdb": classify_added(am, "mdb"), "added_enst": classify_added(ae, "enst"), "replaced_mdb": rm, "replaced_enst": re_,
             "n_tracks": {"mdb": len(mt), "enst": len(et)}}
        res[nm] = r; print("==", nm, flush=True)
        for k in ("mdb_sep", "enst_sep_c1optional"):
            v = r[k]; print(f"  {k:20s} crash P/R/F {v['crash_PRF']} ({v['n_est_crash']}/{v['n_ref_crash']}) ride P/R {v['ride_PR']} hat P/R {v['hihat_PR']} F1 {v['F1']} 1to1 {v['cym_1to1']}")
        print("  added mdb", r["added_mdb"], "\n  added enst", r["added_enst"], "\n  replaced", rm, re_, flush=True)
    json.dump(res, open("/Volumes/maxone/chartgen/post/hyst/real_results.json", "w"), indent=1, default=float)
