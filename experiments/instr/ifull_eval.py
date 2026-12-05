"""Evaluate one ifull run (or "start" = sft_big.pt) with the pilot's fixed threshold procedure and the corrected MDB / ENST scorers.
Usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/ifull_eval.py <name|start> [--tag prov] [--out_dir D]
  <name> -> checkpoint <out_dir>/<name>.pt (e.g. control_s0, full_s0, full_aug_s1); outputs <out_dir>/eval_<name>[_<tag>].json and probs_<name>[_<tag>].npz
Thresholds (as ipilot_eval.py): kick / snare / y_tom / y_cym tuned on 40 chart TRAIN songs (seed 123) + the instrument dev pool; tom columns decoded as p_any;
 merged tom, b_cym, g_cym tuned on the instrument dev pool only; merged-cymbal threshold (chart-val metric c) on chart40 + dev pool with b/g cymbal and tom merged.
Instrument dev pool = ICache dev sep, source egmd only (195 songs)  +  SFull dev sep (181 songs when the SFull cache is final; the JSON records how many
 songs the SFull cache held: "sfull_n_songs" / "sfull_n_dev" -- evals made with a partial cache must be redone).
MDB / ENST / chart val are never used for tuning or selection.
"""
import argparse, json, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from common import Corpus, gpu_slot, predict, tune_thresholds, score, decode_fast
from chartgen.events import Events
from chartgen.model import load
from icache import ICache
from sfull import SFull
import mdb, enst
from ipilot_common import p_any

ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--tag", default=""); ap.add_argument("--out_dir", default="/Volumes/maxone/chartgen/instruments/ifull")
ap.add_argument("--ckpt", default=None)
a = ap.parse_args(); V = a.name; dev = "mps"; OUT = a.out_dir.rstrip("/") + "/"; SUF = V + (f"_{a.tag}" if a.tag else "")
log = lambda m: print(time.strftime("%H:%M:%S"), SUF, m, flush=True)

def remap(ev, mp):
    p = np.asarray(ev.pads).astype(int); p = np.array([mp.get(int(x), int(x)) for x in p], int)
    return Events(np.asarray(ev.times, float), p.astype(np.int8))
def merge_tom(P):
    P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
def merge_both(P):
    P = merge_tom(P); P[:, 5] = p_any(P, 5, 7); P[:, 7] = 0; return P

c = Corpus(); ic = ICache(); sf = SFull()
chart40 = [c.train[i] for i in np.random.default_rng(123).choice(len(c.train), 40, replace=False)]
dev_e = ic.select(ic.dev, cond="sep", source="egmd"); dev_s = sf.select(sf.dev, cond="sep")
instdev = [(ic, s, "egmd") for s in dev_e] + [(sf, s, "star") for s in dev_s]
mtr = {k: mdb.tracks(k) for k in ("sep", "clean")}
etr = enst.tracks("sep"); ereal = {t.name for t in enst.tracks("sep", "real")}
log(f"chart40 {len(chart40)}, instrument dev sep: egmd {len(dev_e)} + sfull {len(dev_s)} (sfull cache holds {len(sf.songs)} songs), val {len(c.val)}, mdb {len(mtr['sep'])}, enst {len(etr)} (real {len(ereal)})")
with gpu_slot(log):
    m, ck = load("/Volumes/maxone/chartgen/checkpoints/sft_big.pt" if V == "start" else (a.ckpt or f"{OUT}{V}.pt"), dev)
    P40 = [predict(m, c.song_feats(s), dev) for s in chart40]
    Pdev = [predict(m, src.song_feats(s), dev) for src, s, _ in instdev]
    Pval = [predict(m, c.song_feats(s), dev) for s in c.val]
    Pm = {k: {t.name: predict(m, t.feats, dev) for t in mtr[k]} for k in mtr}
    Pe = {t.name: predict(m, t.feats, dev) for t in etr}
log("predicted")
np.savez_compressed(f"{OUT}probs_{SUF}.npz", **{f"mdb_{k}/{n}": p.astype(np.float16) for k in Pm for n, p in Pm[k].items()},
                    **{f"enst_sep/{n}": p.astype(np.float16) for n, p in Pe.items()})

# ---- thresholds
ref40 = [c.ref(s) for s in chart40]; refdev = [src.ref(s) for src, s, _ in instdev]
A = [(merge_tom(p), r) for p, r in zip(P40, ref40)] + [(merge_tom(p), remap(r, {6: 4})) for p, r in zip(Pdev, refdev)]
th_pool = tune_thresholds(A)
th_dev = tune_thresholds(A[len(P40):])
th = th_pool.copy(); th[4] = th_dev[4]; th[5] = th_dev[5]; th[6] = th_dev[4]; th[7] = th_dev[7]
B = [(merge_both(p), remap(r, {7: 5, 6: 4})) for p, r in zip(P40, ref40)] + [(merge_both(p), remap(r, {7: 5, 6: 4})) for p, r in zip(Pdev, refdev)]
th_b = tune_thresholds(B); th_any = th.copy(); th_any[5] = th_b[5]
log(f"thresholds {np.round(th, 2).tolist()}  merged-cym th {th_any[5]}")
res = {"variant": V, "tag": a.tag, "thresholds": th.tolist(), "th_cym_any": float(th_any[5]),
       "pool": {"egmd_dev_sep": len(dev_e), "sfull_dev_sep": len(dev_s), "sfull_n_songs": len(sf.songs), "sfull_n_dev": len(sf.dev), "chart40": len(chart40)}}

def dec(P): return decode_fast(merge_tom(P), th)   # tom columns merged (p_any in the b_tom column), cymbals native

KEY = "cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"
def tp_of(d):  # per-class [tp, n_est, n_ref] recovered from the (3-decimal rounded) per-track p / r
    out = {}
    for k, v in d["per_class"].items():
        tp = int(round(v["r"] * v["n_ref"])) if v["n_ref"] else 0
        assert v["n_ref"] < 1000 or v["n_est"] == 0, "per-track counts too large to recover tp"
        out[k] = [tp, v["n_est"], v["n_ref"]]
    return out
def per_track(fn, trs):
    o = {}
    for t in trs:
        d = fn(t); o[t.name] = {"counts_tp_nest_nref": tp_of(d), "cym_1to1": d["cym_1to1"]}
    return o

# ---- MDB / ENST (real recordings: report only)
for k in ("sep", "clean"):
    ev = {n: dec(p) for n, p in Pm[k].items()}
    res[f"mdb_{k}"] = mdb.score(ev, k)
    res[f"mdb_{k}_tracks"] = {t.name: mdb.score(ev, k, trs=[t])[KEY] for t in mtr[k]}      # old nearest-event matrix (kept for continuity)
    res[f"mdb_{k}_tracks_full"] = per_track(lambda t: mdb.score(ev, k, trs=[t]), mtr[k])
    print(mdb.summary(f"{SUF} mdb {k}", res[f"mdb_{k}"]), "cym_1to1", res[f"mdb_{k}"]["cym_1to1"], flush=True)
ev = {n: dec(p) for n, p in Pe.items()}
for c1 in ("crash", "optional"):
    res[f"enst_sep_c1{c1}"] = enst.score(ev, "sep", c1=c1)
    res[f"enst_sep_real_c1{c1}"] = enst.score(ev, "sep", "real", c1=c1)
    res[f"enst_sep_midi_c1{c1}"] = enst.score(ev, "sep", "midi", c1=c1)
    res[f"enst_sep_tracks_c1{c1}"] = per_track(lambda t: enst.score(ev, "sep", trs=[t], c1=c1), etr)
    print(enst.summary(f"{SUF} enst sep c1={c1}", res[f"enst_sep_c1{c1}"]), "cym_1to1", res[f"enst_sep_c1{c1}"]["cym_1to1"], flush=True)
res["enst_real_names"] = sorted(ereal)

# ---- instrument dev (sep): pooled, E-GMD, STAR
PD = [(merge_tom(p), remap(r, {6: 4})) for p, r in zip(Pdev, refdev)]
PADN = {3: "hihat", 5: "ride", 7: "crash"}
def cym_conf(evs, refs_fine):
    M = np.zeros((3, 4), np.int64); M1 = np.zeros((3, 4), np.int64); fine = {}
    for e, (t, pads, fn) in zip(evs, refs_fine):
        pe = np.asarray(e.pads); te = np.asarray(e.times, float); ci = np.isin(pe, [3, 5, 7]); te, pe = te[ci], pe[ci]
        for tt, pp, ff in zip(t, pads, fn):
            if pp not in (3, 5, 7): continue
            r = {3: 0, 5: 1, 7: 2}[int(pp)]; col = 3
            if len(te):
                j = int(np.argmin(np.abs(te - tt)))
                if abs(te[j] - tt) <= 0.05: col = {3: 0, 5: 1, 7: 2}[int(pe[j])]
            M[r, col] += 1; fine.setdefault(ff, np.zeros(4, np.int64))[col] += 1
        rm = np.isin(np.asarray(pads), [3, 5, 7])
        if rm.any() or len(te):
            M1 += mdb._cym_1to1(te, np.array([PADN[int(p)] for p in pe], dtype=object), np.asarray(t, float)[rm],
                                np.array([PADN[int(p)] for p in np.asarray(pads)[rm]], dtype=object))
    return M, M1, fine
res["instdev_sep"] = {"note": "b_tom = merged mid+floor tom; cym_confusion = nearest event within 50 ms (as pilot), cym_1to1 = one-to-one"}
for key, sel in (("all", [True] * len(instdev)), ("egmd", [x[2] == "egmd" for x in instdev]), ("star", [x[2] == "star" for x in instdev])):
    idx = [i for i, s_ in enumerate(sel) if s_]
    if not idx: continue
    sd = score([PD[i] for i in idx], th)
    M, M1, fine = cym_conf([dec(Pdev[i]) for i in idx], [instdev[i][0].ref_fine(instdev[i][1]) for i in idx])
    res["instdev_sep"][key] = {"n_songs": len(idx), "f1": sd["f1"], "per_class_f1": sd["per_class"], "counts_tp_nest_nref": sd["counts"],
                               "cym_confusion": M.tolist(), "cym_1to1": M1.tolist(), "cym_by_fine_cols_hihat_ride_crash_none": {k: v.tolist() for k, v in sorted(fine.items())}}
    log(f"instdev {key} ({len(idx)} songs) F1 {sd['f1']:.3f} {sd['per_class']} cym {M.tolist()} 1to1 {M1.tolist()}")

# ---- chart val
refv = [c.ref(s) for s in c.val]
tn = th.copy(); tn[6] = th[4]
sa = score(list(zip(Pval, refv)), tn)                                     # strict 8 columns as trained, native decode
sb = score([(merge_tom(p), remap(r, {6: 4})) for p, r in zip(Pval, refv)], th)
sc = score([(merge_both(p), remap(r, {7: 5, 6: 4})) for p, r in zip(Pval, refv)], th_any)
res["chart_val"] = {"n_songs": len(c.val), "a_strict8": sa["f1"], "b_tom_merged": sb["f1"], "c_tom_and_cym_merged": sc["f1"],
                    "per_class_a": sa["per_class"], "per_class_b": sb["per_class"], "per_class_c": sc["per_class"]}
log(f"chart val strict {sa['f1']:.4f} tom-merged {sb['f1']:.4f} tom+cym-merged {sc['f1']:.4f}")
json.dump(res, open(f"{OUT}eval_{SUF}.json", "w"), indent=1, default=float)
log("done")
