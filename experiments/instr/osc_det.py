"""Decode the inst_all pilot model on MDB/ENST sep exactly as ipilot_eval.py (thresholds from eval_inst_all.json, tom columns merged)
and save a window for every DETECTED cymbal event (pads 3,5,7 = y_cym,b_cym,g_cym) + per-track context (mean over detected cymbal events).
Usage: CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/osc_det.py"""
import sys, json, pickle
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from common import gpu_slot, predict, decode_fast
from chartgen.model import load
from ipilot_common import OUT as IP, p_any
import mdb, enst
from osc_data import win, OUT
log = lambda m: print(m, flush=True)
th = np.array(json.load(open(IP / "eval_inst_all.json"))["thresholds"], np.float32)
def merge_tom(P):
    P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
trs = [("mdb", t) for t in mdb.tracks("sep")] + [("enst", t) for t in enst.tracks("sep")]
res = {"X": [], "pad": [], "time": [], "track": [], "bench": []}; ctx = []; names = []; allev = {}
with gpu_slot(log):
    m, ck = load(str(IP / "inst_all.pt"), "mps")
    for bench, t in trs:
        P = predict(m, t.feats, "mps")
        ev = decode_fast(merge_tom(P), th)
        allev[f"{bench}/{t.name}"] = (np.asarray(ev.times, float), np.asarray(ev.pads).astype(int))
        k = np.isin(ev.pads, [3, 5, 7]); et = np.asarray(ev.times, float)[k]; ep = np.asarray(ev.pads)[k]
        ws = [win(t.feats, int(round(x * 100))) for x in et]
        tid = len(ctx); names.append(f"{bench}/{t.name}")
        ctx.append(np.mean(ws, 0).astype(np.float16) if ws else np.zeros((84, 84), np.float16))
        for x, p, w in zip(et, ep, ws):
            res["X"].append(w.astype(np.float16)); res["pad"].append(int(p)); res["time"].append(float(x)); res["track"].append(tid); res["bench"].append(bench)
        log(f"{bench}/{t.name} events {len(ev.times)} cym {len(et)}")
np.save(OUT + "det_X.npy", np.stack(res.pop("X"))); np.save(OUT + "det_ctx.npy", np.stack(ctx))
np.savez(OUT + "det_meta.npz", names=np.array(names), **{k: np.array(v) for k, v in res.items()})
pickle.dump(allev, open(OUT + "det_events.pkl", "wb"))
