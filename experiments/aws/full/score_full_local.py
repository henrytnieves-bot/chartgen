"""Local CPU scoring of train_full_aws.py runs (probs_<name>.npz) with the cache's eval_refs (no .npz songs needed) and the local MDB/ENST loaders.
  .venv/bin/python experiments/aws/full/score_full_local.py --cache <cache dir (songs.json, eval_refs.*)> --dir <dir with probs_*.npz> NAME [NAME ...] [--out DIR]
Thresholds are tuned on tune60 exactly like experiments/capacity/size_eval.py: (th) low toms AND blue/green cymbals merged (probabilities p_any, refs 6->4, 7->5) for the
chart scores; (th_nat) toms merged only for MDB/ENST and for variant (c). For val31 and val200 separately:
  (a) merged  : standard micro F1 at 50 ms, as size_score_aws.py
  (b) kickadj : (a) but estimated kicks that match no reference kick and lie within 50 ms of a kick2x (Expert+ double-kick) time are not counted (they are real hits the chart omits)
  (c) unmerged: blue ride vs green crash kept separate (toms merged only; thresholds th_nat)
Per variant: micro F1, per-class F1, song-level bootstrap 95% CI (resampling songs, --boot draws, fixed seed). With >=2 names: paired differences (second minus first,
same resamples, songs present in both) for every pair. Writes eval_<name>.json (+ eval_pairs.json) into --out (default --dir)."""
import sys, json, argparse, os, time
from pathlib import Path
R_ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(R_ / "experiments")); sys.path.insert(0, str(R_ / "experiments/instr"))
import numpy as np
from common import tune_thresholds, decode_fast
from chartgen.events import Events, class_counts, micro_f1, prf
from chartgen.labels import CLASS_NAMES

ap = argparse.ArgumentParser(); ap.add_argument("names", nargs="+"); ap.add_argument("--cache", required=True); ap.add_argument("--dir", required=True)
ap.add_argument("--out"); ap.add_argument("--boot", type=int, default=1000); ap.add_argument("--no_real", action="store_true")
a = ap.parse_args(); OUT = Path(a.out or a.dir); OUT.mkdir(parents=True, exist_ok=True)
C = Path(a.cache); ER = np.load(C / "eval_refs.npz"); EJ = json.load(open(C / "eval_refs.json"))

def p_any(P, b, g): return 1 - (1 - P[..., b]) * (1 - P[..., g])
def merge_tom(P): P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
def merge_both(P): P = merge_tom(P); P[:, 5] = p_any(P, 5, 7); P[:, 7] = 0; return P
def remap(ev, mp):
    p = np.array([mp.get(int(x), int(x)) for x in np.asarray(ev.pads)], int)
    return Events(np.asarray(ev.times, float), p.astype(np.int8))
MP = {7: 5, 6: 4}
ref = lambda m: Events(ER[m + "_t"], ER[m + "_p"].astype(np.int8)); k2 = lambda m: ER[m + "_k"]

def match_mask(e, r, tol=0.05):          # greedy one-to-one, same rule as chartgen.events.match_count; mask over e (both sorted)
    m = np.zeros(len(e), bool); i = j = 0
    while i < len(e) and j < len(r):
        d = e[i] - r[j]
        if abs(d) <= tol: m[i] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return m

def counts_kickadj(ev, rf, kk):
    cc = class_counts(ev, rf)
    if len(kk):
        e = np.sort(ev.times[ev.pads == 0]); r = np.sort(rf.times[rf.pads == 0]); un = ~match_mask(e, r)
        near = (np.abs(e[:, None] - kk[None, :]).min(1) <= 0.05) if len(e) else np.zeros(0, bool)
        cc[0, 1] -= int((un & near).sum())
    return cc

def f1c(cs): return micro_f1(cs.sum(0))
def pcf(cs): s = cs.sum(0); return {n: round(prf(*map(int, s[i]))[2], 4) for i, n in enumerate(CLASS_NAMES)}

runs = {}
for name in a.names:
    z = np.load(Path(a.dir) / f"probs_{name}.npz"); P = lambda m: z["s_" + m].astype(np.float32) if "s_" + m in z.files else None
    tune = [m for m in EJ["tune60"] if P(m) is not None]
    th = tune_thresholds([(merge_both(P(m)), remap(ref(m), MP)) for m in tune]); th_nat = tune_thresholds([(merge_tom(P(m)), remap(ref(m), {6: 4})) for m in tune])
    res = {"name": name, "n_tune60": len(tune), "thresholds_merged": th.tolist(), "thresholds_native_tomsmerged": th_nat.tolist(), "variants": {}}
    per = {}
    for sp in ("val31", "val200"):
        ms = sorted(m for m in EJ[sp] if P(m) is not None); A, Bk, Cc = [], [], []
        for m in ms:
            p, rf, kk = P(m), ref(m), k2(m)
            ea = decode_fast(merge_both(p), th); ra = remap(rf, MP); A.append(class_counts(ea, ra)); Bk.append(counts_kickadj(ea, ra, kk))
            Cc.append(class_counts(decode_fast(merge_tom(p), th_nat), remap(rf, {6: 4})))
        for vn, arr in (("merged", A), ("kickadj", Bk), ("unmerged", Cc)): per[(sp, vn)] = (ms, np.array(arr))
    rng = np.random.default_rng(0)
    for (sp, vn), (ms, cs) in per.items():
        n = len(ms)
        if n == 0: continue
        bt = [f1c(cs[rng.integers(0, n, n)]) for _ in range(a.boot)]
        res["variants"][f"{sp}/{vn}"] = {"f1": f1c(cs), "boot95": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))], "per_class_f1": pcf(cs), "n_songs": n,
                                         "counts_tp_nest_nref": cs.sum(0).tolist(), "md5": ms, "per_song_counts": cs.tolist()}
    if not a.no_real and any(k.startswith(("mdb::", "enst::")) for k in z.files):
        import mdb, enst
        Pm = {k[5:]: z[k].astype(np.float32) for k in z.files if k.startswith("mdb::")}; Pe = {k[6:]: z[k].astype(np.float32) for k in z.files if k.startswith("enst::")}
        if Pm:
            trs = [t for t in mdb.tracks("sep") if t.name in Pm]; res["mdb_sep"] = mdb.score({t.name: decode_fast(merge_tom(Pm[t.name]), th_nat) for t in trs}, "sep", trs=trs); res["mdb_n_tracks"] = len(trs)
        if Pe:
            trs = [t for t in enst.tracks("sep") if t.name in Pe]; res["enst_sep_c1optional"] = enst.score({t.name: decode_fast(merge_tom(Pe[t.name]), th_nat) for t in trs}, "sep", c1="optional", trs=trs); res["enst_n_tracks"] = len(trs)
    ck = Path(a.dir) / f"{name}.pt"
    if ck.exists():
        import torch
        c = torch.load(ck, map_location="cpu", weights_only=False); res["meta"] = {k: c.get(k) for k in ("w", "init", "origin", "seed", "steps", "params", "widen_check_max_abs", "torch", "gpu", "n_train_songs")}
        res["monitor_curve"] = [(r["step"], r["monitor_loss"]) for r in c["curve"] if "monitor_loss" in r]
    runs[name] = (res, per)
    json.dump(res, open(OUT / f"eval_{name}.json", "w"), indent=1)

pairs = {}
if len(a.names) > 1:
    for i in range(len(a.names)):
        for j in range(i + 1, len(a.names)):
            A_, B_ = a.names[i], a.names[j]
            for key in runs[A_][1]:
                (ma, ca), (mb, cb) = runs[A_][1][key], runs[B_][1][key]; com = sorted(set(ma) & set(mb))
                if not com: continue
                xa = np.array([ca[ma.index(m)] for m in com]); xb = np.array([cb[mb.index(m)] for m in com]); n = len(com); rng = np.random.default_rng(1)
                d = []
                for _ in range(a.boot): k = rng.integers(0, n, n); d.append(f1c(xb[k]) - f1c(xa[k]))
                pairs[f"{B_} - {A_} | {key[0]}/{key[1]}"] = {"diff": f1c(xb) - f1c(xa), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "frac_boot_gt0": float(np.mean(np.array(d) > 0)), "n_songs": n}
    json.dump(pairs, open(OUT / "eval_pairs.json", "w"), indent=1)

print(f"{'run':24s} {'set/variant':18s} {'F1':>7s} {'95% CI':>17s} {'n':>4s}  per-class F1 (" + " ".join(c[:6] for c in CLASS_NAMES) + ")")
for name, (res, _) in runs.items():
    for k, v in res["variants"].items():
        print(f"{name:24s} {k:18s} {v['f1']:7.4f} [{v['boot95'][0]:.4f},{v['boot95'][1]:.4f}] {v['n_songs']:4d}  " + " ".join(f"{x:.2f}" for x in v["per_class_f1"].values()))
    if "mdb_sep" in res: print(f"{name:24s} MDB sep F1 {res['mdb_sep']['f1']} ({res['mdb_n_tracks']} tracks)")
    if "enst_sep_c1optional" in res: print(f"{name:24s} ENST sep F1 {res['enst_sep_c1optional']['f1']} ({res['enst_n_tracks']} tracks)")
for k, v in pairs.items(): print(f"PAIR {k}: diff {v['diff']:+.4f} CI [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}] P(>0) {v['frac_boot_gt0']:.2f} n={v['n_songs']}")
