"""Stage 2 (project env): score ADT-STR raw notes on MDB with mdb.score, and the teacher-relabel test on GRPO v1 events.
Pad mapping fixed a priori (target convention): ADT-STR class pitch -> chart pad
 35,36 kick->0 | 37 side stick,38,40 snare->1 | 42 closed hh,44 open hh->3 (y_cym) | 48 ride (also ride bell)->5 (b_cym)
 46 crash,49 china,51 splash->7 (g_cym) | 47 high tom->2 | 45 mid tom,41 floor tom->4 (b_tom, = 'low tom' scoring class)
 43 pedal hh, 39 clap, 50 tambourine and the percussion classes: dropped.
Usage: uv run python experiments/instr/adtstr_score.py [variant]
"""
import json, os, pickle, sys
from pathlib import Path
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
import mdb
from chartgen import config
from chartgen.events import Events

A = config.DATA_ROOT / "instruments" / "adtstr"
variant = sys.argv[1] if len(sys.argv) > 1 else "setting-tau-0.8"
MAP = {35: 0, 36: 0, 37: 1, 38: 1, 40: 1, 42: 3, 44: 3, 48: 5, 46: 7, 49: 7, 51: 7, 47: 2, 45: 4, 41: 4}
MAP_MIDHIGH = {**MAP, 45: 2}  # alternative reading (MDB scorer puts mid-high toms in 'high_tom'); reported, NOT selected
CYM, TOM = {3, 5, 7}, {2, 4, 6}

def load(cond, mp=MAP):
    out = {}
    for tr in mdb.tracks("sep"):
        a = np.load(A / "raw" / variant / cond / f"{tr.name}.npy")
        k = np.array([int(p) in mp for p in a[:, 1]], bool) if len(a) else np.zeros(0, bool)
        a = a[k]; o = np.argsort(a[:, 0]) if len(a) else []
        out[tr.name] = Events(a[o, 0] if len(a) else np.zeros(0), np.array([mp[int(p)] for p in a[o, 1]], np.int8), np.ones(len(a), np.float32))
    return out

def v1_events(trs):
    f = A / "v1_events.pkl"
    if f.exists(): return pickle.load(open(f, "rb"))
    from common import decode_fast, predict
    from chartgen.model import load as mload
    ev = {}
    m, c = mload(str(config.DATA_ROOT / "experiments/rl_grpo_fix/v1_best.pt"), "cpu")  # CPU: avoids a GPU slot, small model
    th = np.asarray(c["thresholds"], np.float32)
    for t in trs: ev[t.name] = decode_fast(predict(m, t.feats, "cpu"), th)
    pickle.dump(ev, open(f, "wb")); return ev

def relabel(base, teacher, tol=0.05, cym=True, tom=True):
    out = {}
    for n, e in base.items():
        te = teacher[n]; pads = e.pads.copy()
        for fam, on in ((CYM, cym), (TOM, tom)):
            if not on: continue
            tm = np.isin(te.pads, list(fam)); tt, tp = te.times[tm], te.pads[tm]
            if not len(tt): continue
            for i in np.nonzero(np.isin(e.pads, list(fam)))[0]:
                j = int(np.argmin(np.abs(tt - e.times[i])))
                if abs(tt[j] - e.times[i]) <= tol:
                    if fam is TOM and pads[i] in (4, 6) and tp[j] in (4, 6): continue  # b/g interchangeable: keep
                    pads[i] = tp[j]
        out[n] = Events(e.times, pads.astype(np.int8), e.probs)
    return out

if __name__ == "__main__":
    trs = mdb.tracks("sep"); res = {}
    T = {c: load(c) for c in ("stem", "mix")}
    for c, tn in (("stem", "sep"), ("mix", "sep")):
        r = mdb.score(T[c], "sep"); res[f"ADT-STR {variant} on {c}"] = r; print(mdb.summary(f"ADT-STR {c}", r))
        print("  conf", r["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"], json.dumps(r["per_class"]))
        r = mdb.score(load(c, MAP_MIDHIGH), "sep"); res[f"ADT-STR {variant} on {c} [mid tom->y_tom alt]"] = r; print(mdb.summary(f"  alt mid->high {c}", r))
    base = v1_events(trs)
    r = mdb.score(base, "sep"); res["GRPO v1 358 alone"] = r; print(mdb.summary("GRPO v1 alone", r)); print("  conf", r["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"])
    for c in ("stem", "mix"):
        for nm, kw in (("cym+tom", {}), ("cym only", dict(tom=False)), ("tom only", dict(cym=False))):
            r = mdb.score(relabel(base, T[c], **kw), "sep"); res[f"GRPO v1 + teacher({c}) relabel {nm}"] = r
            print(mdb.summary(f"v1+teacher {c} {nm}", r)); print("  conf", r["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"])
    (A / f"results_{variant}.json").write_text(json.dumps(res, indent=1))
