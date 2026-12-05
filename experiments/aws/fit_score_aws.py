"""Score the fit-test probabilities produced on AWS by train_fit_aws.py with the unchanged local scorer (fit_common.report: thresholds re-tuned on
the same 20 songs, micro F1 at 50 ms). CPU only. Usage:
  CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big .venv/bin/python experiments/aws/fit_score_aws.py <dir with *.probs_*.npz> [names...]
Writes <dir>/<NAME>.result.json (same fields as the local fit_train.py result) for every variant found."""
import sys, json, glob, os, re
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "experiments/instr")
import numpy as np
from multiprocessing import Pool

DIR = sys.argv[1]; ONLY = set(sys.argv[2:])
_refs = {}
def refs_for(variant):
    k = "E" if variant == "E" else "chart"
    if k not in _refs:
        from fit_common import SEL
        sel = json.load(open(SEL))
        if k == "E":
            from icache import ICache
            src = ICache(); _refs[k] = [src.ref(src.train[d["idx"]]) for d in sel["egmd"]]
        else:
            from common import Corpus
            src = Corpus(); _refs[k] = [src.ref(src.train[d["idx"]]) for d in sel["chart"]]
    return _refs[k]

def load_probs(path):
    z = np.load(path); out = []
    for i in range(len(z.files)):
        p = z[f"p{i}"]; out.append(p.astype(np.float32) / 255.0 if p.dtype == np.uint8 else p.astype(np.float32))
    return out

def one(job):
    name, variant, step, path = job
    from fit_common import report
    r = report(list(zip(load_probs(path), refs_for(variant))))
    return name, step, r

if __name__ == "__main__":
    jobs = []
    for tj in sorted(glob.glob(f"{DIR}/*.train.json")):
        t = json.load(open(tj)); name = t["name"]
        if ONLY and name not in ONLY: continue
        if os.path.exists(f"{DIR}/{name}.result.json") or not os.path.exists(f"{DIR}/{name}.probs_final.npz"): continue
        for c in t["curve"]:
            last = c["step"] == t["args"]["steps"]
            jobs.append((name, t["variant"], c["step"], f"{DIR}/{name}.probs_final.npz" if last else f"{DIR}/{name}.probs_step{c['step']}.npz"))
    print(len(jobs), "evaluations", flush=True)
    res = {}
    with Pool(3) as pool:
        for name, step, r in pool.imap_unordered(one, jobs):
            res.setdefault(name, {})[step] = r; print(name, step, round(r["f1"], 4), flush=True)
    for name, d in res.items():
        t = json.load(open(f"{DIR}/{name}.train.json")); steps = sorted(d); fin = d[steps[-1]]
        loss = {c["step"]: c["loss"] for c in t["curve"]}
        curve = [{"step": s, "f1": d[s]["f1"], "lane_f1": d[s]["lane_f1"], "loss": loss[s], "per_class": d[s]["per_class"]} for s in steps]
        best = max(c["f1"] for c in curve)
        fin.update(variant=t["variant"], name=name, steps=t["args"]["steps"], lr=t["args"]["lr"], final_f1=fin["f1"], best_curve_f1=best,
                   plateau_step_within_0p005_of_best=next(c["step"] for c in curve if c["f1"] >= best - 0.005), curve=curve,
                   n_frames=t["n_frames"], params=t["params"], where="aws", train_seconds=t["curve"][-1]["sec"])
        json.dump(fin, open(f"{DIR}/{name}.result.json", "w"), indent=1)
        print(f"{name}: final F1 {fin['f1']:.4f} best {best:.4f} P {fin['precision']:.3f} R {fin['recall']:.3f} params {t['params']} per_class {fin['per_class']}", flush=True)
