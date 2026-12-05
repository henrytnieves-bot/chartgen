"""One evaluation procedure for every size-sweep checkpoint (and the sft_big reference).
Usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2 uv run python experiments/capacity/size_eval.py <name|start>
  <name> -> OUT/<name>.pt (state_dict + meta), writes OUT/eval_<name>.json.
Procedure: thresholds tuned on the 60 fixed chart60 TRAIN songs (seed 123) with low toms merged (p_any in the b_tom column, refs 6->4) AND blue/green cymbals
merged (p_any in b_cym, refs 7->5); F1 = strict micro F1 (50 ms) on the 31 val songs and on the 150 tune_small train songs (in-sample), same thresholds.
MDB / ENST (sep; report only): decoded with thresholds tuned on chart60 with toms merged only (cymbal colours native, as the scorers distinguish ride/crash).
"""
import sys, json, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/capacity")
import numpy as np, torch
from common import Corpus, gpu_slot, predict, tune_thresholds, score, decode_fast
from chartgen.events import Events, class_counts, micro_f1
from size_common import *
import mdb, enst

name = sys.argv[1]; dev = "mps"; log = lambda m: print(time.strftime("%H:%M:%S"), "eval", name, m, flush=True)
def p_any(P, b, g): return 1 - (1 - P[..., b]) * (1 - P[..., g])
def merge_tom(P): P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
def merge_both(P): P = merge_tom(P); P[:, 5] = p_any(P, 5, 7); P[:, 7] = 0; return P
def remap(ev, mp):
    p = np.array([mp.get(int(x), int(x)) for x in np.asarray(ev.pads)], int)
    return Events(np.asarray(ev.times, float), p.astype(np.int8))

c = Corpus(); chart60, tune150, monitor = splits(c)
S60 = [c.train[i] for i in chart60]; S150 = [c.train[i] for i in tune150]
mtr = mdb.tracks("sep"); etr = enst.tracks("sep")
log(f"chart60 {len(S60)} tune150 {len(S150)} val {len(c.val)} mdb {len(mtr)} enst {len(etr)}")
with gpu_slot(log):
    if name == "start":
        from chartgen.model import load
        m, ck = load("/Volumes/maxone/chartgen/checkpoints/sft_big.pt", dev); meta = {"w": 1.0, "params": n_params(m)}
    else:
        ck = torch.load(OUT / f"{name}.pt", map_location="cpu", weights_only=False)
        m = build(ck["w"], False); m.load_state_dict(ck["state_dict"]); m = m.to(dev); meta = {k: ck[k] for k in ("w", "adtof", "seed", "steps", "params", "curve", "train_seconds_incl_eval")}
    P60 = [predict(m, c.song_feats(s), dev) for s in S60]; Pv = [predict(m, c.song_feats(s), dev) for s in c.val]
    P150 = [predict(m, c.song_feats(s), dev) for s in S150]
    Pm = {t.name: predict(m, t.feats, dev) for t in mtr}; Pe = {t.name: predict(m, t.feats, dev) for t in etr}
log("predicted")
MP = {7: 5, 6: 4}
R60 = [c.ref(s) for s in S60]; Rv = [c.ref(s) for s in c.val]; R150 = [c.ref(s) for s in S150]
th = tune_thresholds([(merge_both(p), remap(r, MP)) for p, r in zip(P60, R60)])
th_nat = tune_thresholds([(merge_tom(p), remap(r, {6: 4})) for p, r in zip(P60, R60)])
log(f"thresholds {np.round(th, 2).tolist()}")
def evaluate(P, R):
    evs = [decode_fast(merge_both(p), th) for p in P]; refs = [remap(r, MP) for r in R]
    d = score_ev(evs, refs); per = [class_counts(e, r) for e, r in zip(evs, refs)]
    return d, np.array(per)
from common import score_events as score_ev
dv, per_v = evaluate(Pv, Rv); d150, per_150 = evaluate(P150, R150); d60, _ = evaluate(P60, R60)
rng = np.random.default_rng(0); n = len(per_v)
boot = [micro_f1(per_v[rng.integers(0, n, n)].sum(0)) for _ in range(1000)]
res = {"name": name, "meta": {k: v for k, v in meta.items() if k != "curve"}, "thresholds_merged": th.tolist(), "thresholds_native_tomsmerged": th_nat.tolist(),
       "val31": {"f1": dv["f1"], "per_class": dv["per_class"], "counts_tp_nest_nref": dv["counts"], "n_songs": n, "boot95_song_resample": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                 "per_song_counts": per_v.tolist()},
       "tune150_insample": {"f1": d150["f1"], "per_class": d150["per_class"], "counts_tp_nest_nref": d150["counts"], "n_songs": len(per_150)},
       "chart60_tuning_songs": {"f1": d60["f1"]}}
ev = {n_: decode_fast(merge_tom(p), th_nat) for n_, p in Pm.items()}; res["mdb_sep"] = mdb.score(ev, "sep"); print(mdb.summary(f"{name} mdb", res["mdb_sep"]), flush=True)
ev = {n_: decode_fast(merge_tom(p), th_nat) for n_, p in Pe.items()}; res["enst_sep_c1optional"] = enst.score(ev, "sep", c1="optional"); print(enst.summary(f"{name} enst", res["enst_sep_c1optional"]), flush=True)
if name != "start":
    cur = meta["curve"]; res["final_train_loss_last250"] = cur[-1]["train_loss"]; res["final_train60_loss"] = cur[-1].get("train60_loss")
    res["monitor_curve"] = [(r["step"], r["monitor_loss"]) for r in cur if "monitor_loss" in r]
json.dump(res, open(OUT / f"eval_{name}.json", "w"), indent=1)
log(f"val31 F1 {dv['f1']:.4f} (boot95 {res['val31']['boot95_song_resample']}) tune150 F1 {d150['f1']:.4f} mdb {res['mdb_sep']['f1']} enst {res['enst_sep_c1optional']['f1']}")
