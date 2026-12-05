"""Evaluate one ipilot variant: thresholds (fixed procedure), MDB / ENST / instrument dev / chart val.
Usage: CHARTGEN_CACHE=... CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/ipilot_eval.py <variant|start>
Thresholds: classes kick, snare, y_tom, y_cym: pooled over 40 chart TRAIN songs (seed 123) + instrument DEV sep songs.
 b_tom (tom merged, p_any of the two columns), b_cym, g_cym: instrument DEV sep songs only (strict instrument labels).
 merged-cymbal threshold (chart-val metric c): pooled chart40 + inst dev with b/g cymbal and b/g tom merged.
MDB / ENST / chart val are never used for tuning or selection.
"""
import json, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from common import Corpus, gpu_slot, predict, tune_thresholds, score, decode_fast, THRESH_GRID
from chartgen.events import Events
from chartgen.model import load
from icache import ICache
import mdb, enst
from ipilot_common import *

V = sys.argv[1]; dev = "mps"
log = lambda m: print(time.strftime("%H:%M:%S"), V, m, flush=True)

def remap(ev, mp):
    p = np.asarray(ev.pads).astype(int); p = np.array([mp.get(int(x), int(x)) for x in p], int)
    return Events(np.asarray(ev.times, float), p.astype(np.int8))

def merge_tom(P):
    P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
def merge_both(P):
    P = merge_tom(P); P[:, 5] = p_any(P, 5, 7); P[:, 7] = 0; return P

c = Corpus(); ic = ICache()
chart40 = [c.train[i] for i in np.random.default_rng(123).choice(len(c.train), 40, replace=False)]
instdev = ic.select(ic.dev, cond="sep")
mtr = {k: mdb.tracks(k) for k in ("sep", "clean")}
etr = enst.tracks("sep"); ereal = {t.name for t in enst.tracks("sep", "real")}
log(f"chart40 {len(chart40)}, instdev sep {len(instdev)}, val {len(c.val)}, mdb {len(mtr['sep'])}, enst {len(etr)} (real {len(ereal)})")
with gpu_slot(log):
    m, ck = load("sft_big.pt" if V == "start" else str(OUT / f"{V}.pt"), dev)
    P40 = [predict(m, c.song_feats(s), dev) for s in chart40]
    Pdev = [predict(m, ic.song_feats(s), dev) for s in instdev]
    Pval = [predict(m, c.song_feats(s), dev) for s in c.val]
    Pm = {k: {t.name: predict(m, t.feats, dev) for t in mtr[k]} for k in mtr}
    Pe = {t.name: predict(m, t.feats, dev) for t in etr}
log("predicted")

# ---- thresholds
ref40 = [c.ref(s) for s in chart40]; refdev = [ic.ref(s) for s in instdev]
A = [(merge_tom(p), r) for p, r in zip(P40, ref40)] + [(merge_tom(p), remap(r, {6: 4})) for p, r in zip(Pdev, refdev)]
th_pool = tune_thresholds(A)
th_dev = tune_thresholds(A[len(P40):])
th = th_pool.copy(); th[4] = th_dev[4]; th[5] = th_dev[5]; th[6] = th_dev[4]; th[7] = th_dev[7]
B = [(merge_both(p), remap(r, {7: 5, 6: 4})) for p, r in zip(P40, ref40)] + [(merge_both(p), remap(r, {7: 5, 6: 4})) for p, r in zip(Pdev, refdev)]
th_b = tune_thresholds(B); th_any = th.copy(); th_any[5] = th_b[5]
log(f"thresholds {np.round(th, 2).tolist()}  merged-cym th {th_any[5]}")
res = {"variant": V, "thresholds": th.tolist(), "th_cym_any": float(th_any[5])}

def dec(P): return decode_fast(merge_tom(P), th)   # tom columns merged (p_any in the b_tom column), cymbals native

# ---- MDB / ENST
def cymtrack(scorefn, trs, preds):
    return {t.name: scorefn(preds, [t]) for t in trs}
KEY = "cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"
for k in ("sep", "clean"):
    ev = {n: dec(p) for n, p in Pm[k].items()}
    res[f"mdb_{k}"] = mdb.score(ev, k)
    res[f"mdb_{k}_tracks"] = {t.name: mdb.score(ev, k, trs=[t])[KEY] for t in mtr[k]}
    print(mdb.summary(f"{V} mdb {k}", res[f"mdb_{k}"]), flush=True)
ev = {n: dec(p) for n, p in Pe.items()}
res["enst_sep"] = enst.score(ev, "sep")
res["enst_sep_real"] = enst.score(ev, "sep", "real")
res["enst_sep_midi"] = enst.score(ev, "sep", "midi")
res["enst_sep_tracks"] = {t.name: enst.score(ev, "sep", trs=[t])[KEY] for t in etr}
res["enst_real_names"] = sorted(ereal)
print(enst.summary(f"{V} enst sep", res["enst_sep"]), flush=True)

# ---- instrument dev (sep)
PD = [(merge_tom(p), remap(r, {6: 4})) for p, r in zip(Pdev, refdev)]
sd = score(PD, th)
res["instdev_sep"] = {"f1": sd["f1"], "per_class_f1": sd["per_class"], "note": "b_tom = merged mid+floor tom", "counts_tp_nest_nref": sd["counts"]}
def cym_conf(evs, refs_fine):
    # rows: hihat / ride / crash (instrument); cols predicted hihat / ride / crash / none; by pad and by fine class
    M = np.zeros((3, 4), np.int64); fine = {}
    for e, (t, pads, fn) in zip(evs, refs_fine):
        pe = np.asarray(e.pads); te = np.asarray(e.times, float); ci = np.isin(pe, [3, 5, 7]); te, pe = te[ci], pe[ci]
        for tt, pp, ff in zip(t, pads, fn):
            if pp not in (3, 5, 7): continue
            r = {3: 0, 5: 1, 7: 2}[int(pp)]; col = 3
            if len(te):
                j = int(np.argmin(np.abs(te - tt)))
                if abs(te[j] - tt) <= 0.05: col = {3: 0, 5: 1, 7: 2}[int(pe[j])]
            M[r, col] += 1; fine.setdefault(ff, np.zeros(4, np.int64))[col] += 1
    return M, fine
M, fine = cym_conf([dec(p) for p in Pdev], [ic.ref_fine(s) for s in instdev])
res["instdev_sep"]["cym_confusion"] = M.tolist()
res["instdev_sep"]["cym_by_fine_cols_hihat_ride_crash_none"] = {k: v.tolist() for k, v in sorted(fine.items())}
log(f"instdev F1 {sd['f1']:.3f} {sd['per_class']} cym {M.tolist()}")

# ---- chart val
refv = [c.ref(s) for s in c.val]
tn = th.copy(); tn[6] = th[4]
a = score(list(zip(Pval, refv)), tn)                                     # strict 8 columns as trained, native decode
b = score([(merge_tom(p), remap(r, {6: 4})) for p, r in zip(Pval, refv)], th)
cc = score([(merge_both(p), remap(r, {7: 5, 6: 4})) for p, r in zip(Pval, refv)], th_any)
res["chart_val"] = {"a_strict8": a["f1"], "b_tom_merged": b["f1"], "c_tom_and_cym_merged": cc["f1"],
                    "per_class_a": a["per_class"], "per_class_b": b["per_class"], "per_class_c": cc["per_class"]}
log(f"chart val strict {a['f1']:.4f} tom-merged {b['f1']:.4f} tom+cym-merged {cc['f1']:.4f}")
json.dump(res, open(OUT / f"eval_{V}.json", "w"), indent=1, default=float)
log("done")
