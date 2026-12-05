"""Report-only: MDB sep / ENST sep (c1 optional) for checkpoint B, before / after the recovery rule, from saved probabilities."""
import os, sys, json
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from chartgen import post_crash as PC
from chartgen.events import Events
from chartgen.labels import Pad
from chartgen.post import Ctx, PNote, NORMAL, sort_notes
from chartgen.tempo import Grid, quantize
import mdb, enst
from common import decode_fast
from ipilot_common import p_any
from crash_eval_lib import with_

ED = json.load(open("/Volumes/maxone/chartgen/instruments/ifull/eval_full_s0.json"))
TH = np.array(ED["thresholds"], np.float32)
Z = np.load("/Volumes/maxone/chartgen/instruments/ifull/probs_full_s0.npz")
def merge_tom(P):
    P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P

def notes_of(ev, grid):
    ticks = quantize(ev.times, ev.pads, grid)
    best = {}
    for t, tm, p in zip(ticks, ev.times, ev.pads): best.setdefault((int(t), int(p)), float(tm))
    return sort_notes([PNote(t, tm, Pad(p), 0.0, NORMAL) for (t, p), tm in best.items()])

def run(cfg, key_prefix, names, th):
    out = {}; nadd = {"added": 0, "crash": 0, "ride": 0}
    for n in names:
        P = merge_tom(Z[f"{key_prefix}/{n}"].astype(np.float32))
        ev = decode_fast(P, th)
        if cfg is None:
            out[n] = ev; continue
        grid = Grid(np.arange(0, len(P) / 100 / 0.5 + 8) * 0.5, [], [])
        ctx = Ctx(probs=P, feats=None, drums_mono=None, grid=grid, thresholds=th)
        notes = notes_of(ev, grid)
        res = PC.apply(list(notes), ctx, cfg)
        have = {(x.tick, int(x.pad)) for x in notes}
        new = [x for x in res if (x.tick, int(x.pad)) not in have]
        nadd["added"] += len(new); nadd["crash"] += sum(int(x.pad) == 7 for x in new); nadd["ride"] += sum(int(x.pad) == 5 for x in new)
        # keep every decoded event untouched (quantising to a fake grid could merge two hits); only append the stage's new notes
        out[n] = Events(np.concatenate([ev.times, [x.time for x in new]]), np.concatenate([ev.pads, [int(x.pad) for x in new]]).astype(np.int8), None).sorted()
    return out, nadd

B = PC.PARAMS
CFG = {"base": None,
  "FINAL (b + bare g.35)": with_(B),
  "(a) th b.65 g.40": "A",
  "(b) any lo.65": with_(B, score="any", lo=0.65, bias=1.0),
  "(b-lo.55)": with_(B, score="any", lo=0.55, bias=1.0),
  "bare-only g.30": with_(B, score="g", lo=2.0, bias=1.0, bare_on=True, bare_pdrum=0.1, bare_lo_bare=0.30),
  "(b)+bare any.50": with_(B, score="any", lo=0.65, bias=1.0, bare_on=True, bare_pdrum=0.05, bare_lo_bare=0.50),
  "(c) sec": with_(B, score="any", lo=0.65, bias=1.0, sec_on=True, sec_lo_sec=0.45, sec_max_tk=0, sec_min_sub=10, sec_radius_s=2.0),
}
TH_A = TH.copy(); TH_A[5] = 0.65; TH_A[7] = 0.40
def fmt(r):
    pc = r["per_class"]; c1 = np.array(r["cym_1to1"])
    return {"crash_PR": (pc["crash"]["p"], pc["crash"]["r"]), "ride_PR": (pc["ride"]["p"], pc["ride"]["r"]), "hihat_R": pc["hihat"]["r"], "hihat_P": pc["hihat"]["p"],
            "F1": r["f1"], "n_est_crash": pc["crash"]["n_est"], "n_ref_crash": pc["crash"]["n_ref"], "n_est_ride": pc["ride"]["n_est"],
            "cym_1to1": r["cym_1to1"], "crash_tp_1to1": int(c1[2, 2]), "ride_tp_1to1": int(c1[1, 1]), "crash_ref_asride": int(c1[2, 1])}
if __name__ == "__main__":
    mt = [t.name for t in mdb.tracks("sep")]; et = [t.name for t in enst.tracks("sep")]
    res = {}
    for name, cfg in CFG.items():
        th = TH_A if cfg == "A" else TH
        cfg_ = None if cfg in (None, "A") else cfg
        evm, am = run(cfg_, "mdb_sep", mt, th); eve, ae = run(cfg_, "enst_sep", et, th)
        r = {"mdb_sep": fmt(mdb.score(evm, "sep")), "enst_sep_c1optional": fmt(enst.score(eve, "sep", c1="optional")), "added_mdb": am, "added_enst": ae}
        res[name] = r
        print("==", name, "added mdb", am, "enst", ae)
        for k in ("mdb_sep", "enst_sep_c1optional"):
            v = r[k]; print(f"  {k:20s} crash P/R {v['crash_PR']} ride P/R {v['ride_PR']} hihat R {v['hihat_R']} F1 {v['F1']} n_est crash {v['n_est_crash']}/{v['n_ref_crash']} 1to1 {v['cym_1to1']}", flush=True)
    json.dump(res, open("/Volumes/maxone/chartgen/post/crash/real_results.json", "w"), indent=1, default=float)
