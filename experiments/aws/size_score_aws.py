"""Local scoring of the size-sweep runs trained on AWS: the SAME procedure as experiments/capacity/size_eval.py, but the forward passes were done
on the cloud GPU (probs_<name>.npz from train_size_aws.py). CPU only. Usage:
  CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big .venv/bin/python experiments/aws/size_score_aws.py <dir> [names...]
Procedure (unchanged): thresholds tuned on the 60 chart60 TRAIN songs with low toms merged AND blue/green cymbals merged; strict micro F1 (50 ms) on
the 31 val songs and the 150 tune_small train songs (in-sample) with those thresholds; MDB / ENST (sep, report only) decoded with thresholds tuned on
chart60 with toms merged only. Writes <dir>/eval_<name>.json."""
import sys, json, time, glob, os
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "experiments/heur_opt")
import numpy as np, torch
from common import Corpus, tune_thresholds, decode_fast, score_events as score_ev
from chartgen.events import Events, class_counts, micro_f1
from size_common import splits
import mdb, enst

DIR = sys.argv[1]; names = sys.argv[2:] or sorted(os.path.basename(p)[6:-4] for p in glob.glob(f"{DIR}/probs_*.npz"))
def p_any(P, b, g): return 1 - (1 - P[..., b]) * (1 - P[..., g])
def merge_tom(P): P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
def merge_both(P): P = merge_tom(P); P[:, 5] = p_any(P, 5, 7); P[:, 7] = 0; return P
def remap(ev, mp):
    p = np.array([mp.get(int(x), int(x)) for x in np.asarray(ev.pads)], int)
    return Events(np.asarray(ev.times, float), p.astype(np.int8))

c = Corpus(); chart60, tune150, monitor = splits(c)
S60 = [c.train[i] for i in chart60]; S150 = [c.train[i] for i in tune150]
mtr = mdb.tracks("sep"); etr = enst.tracks("sep")
nm = json.load(open("/Volumes/maxone/chartgen/aws/bundle/eval/names.json"))
assert nm["val_md5"] == [s["md5"] for s in c.val] and nm["tune150_idx"] == tune150 and nm["chart60_idx"] == chart60
assert nm["mdb"] == [t.name for t in mtr] and nm["enst"] == [t.name for t in etr]
MP = {7: 5, 6: 4}
R60 = [c.ref(s) for s in S60]; Rv = [c.ref(s) for s in c.val]; R150 = [c.ref(s) for s in S150]
for name in names:
    if os.path.exists(f"{DIR}/eval_{name}.json"): continue
    z = np.load(f"{DIR}/probs_{name}.npz"); g = lambda k, n: [z[f"{k}_{i}"].astype(np.float32) for i in range(n)]
    P60, Pv, P150 = g("chart60", len(S60)), g("val", len(c.val)), g("tune150", len(S150))
    Pm = dict(zip(nm["mdb"], g("mdb", len(mtr)))); Pe = dict(zip(nm["enst"], g("enst", len(etr))))
    for P, S in ((P60, S60), (Pv, c.val), (P150, S150)): assert all(len(p) == s["len"] for p, s in zip(P, S))
    ck = torch.load(f"{DIR}/{name}.pt", map_location="cpu", weights_only=False); meta = {k: ck[k] for k in ("w", "adtof", "seed", "steps", "params", "curve", "train_seconds_incl_eval")}
    th = tune_thresholds([(merge_both(p), remap(r, MP)) for p, r in zip(P60, R60)])
    th_nat = tune_thresholds([(merge_tom(p), remap(r, {6: 4})) for p, r in zip(P60, R60)])
    def evaluate(P, R):
        evs = [decode_fast(merge_both(p), th) for p in P]; refs = [remap(r, MP) for r in R]
        return score_ev(evs, refs), np.array([class_counts(e, r) for e, r in zip(evs, refs)])
    dv, per_v = evaluate(Pv, Rv); d150, per_150 = evaluate(P150, R150); d60, _ = evaluate(P60, R60)
    rng = np.random.default_rng(0); n = len(per_v)
    boot = [micro_f1(per_v[rng.integers(0, n, n)].sum(0)) for _ in range(1000)]
    res = {"name": name, "where": "aws", "meta": {k: v for k, v in meta.items() if k != "curve"}, "thresholds_merged": th.tolist(), "thresholds_native_tomsmerged": th_nat.tolist(),
           "val31": {"f1": dv["f1"], "per_class": dv["per_class"], "counts_tp_nest_nref": dv["counts"], "n_songs": n, "boot95_song_resample": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                     "per_song_counts": per_v.tolist()},
           "tune150_insample": {"f1": d150["f1"], "per_class": d150["per_class"], "counts_tp_nest_nref": d150["counts"], "n_songs": len(per_150)},
           "chart60_tuning_songs": {"f1": d60["f1"]}}
    ev = {n_: decode_fast(merge_tom(p), th_nat) for n_, p in Pm.items()}; res["mdb_sep"] = mdb.score(ev, "sep")
    ev = {n_: decode_fast(merge_tom(p), th_nat) for n_, p in Pe.items()}; res["enst_sep_c1optional"] = enst.score(ev, "sep", c1="optional")
    cur = meta["curve"]; res["final_train_loss_last250"] = cur[-1]["train_loss"]; res["final_train60_loss"] = cur[-1].get("train60_loss")
    res["monitor_curve"] = [(r["step"], r["monitor_loss"]) for r in cur if "monitor_loss" in r]
    json.dump(res, open(f"{DIR}/eval_{name}.json", "w"), indent=1)
    print(f"{name}: params {meta['params']} val31 F1 {dv['f1']:.4f} (boot95 {np.round(res['val31']['boot95_song_resample'], 4).tolist()}) tune150 {d150['f1']:.4f} "
          f"mdb {res['mdb_sep']['f1']} enst {res['enst_sep_c1optional']['f1']} monitor_final {res['monitor_curve'][-1][1]:.4f}", flush=True)
