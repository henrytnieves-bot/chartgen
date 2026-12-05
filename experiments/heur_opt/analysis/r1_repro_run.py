"""Verifier: per-song stats for v1 (base.py) and best_r1.py on a split. Usage: r1_repro_run.py <split>
Prints aggregate summary only. Holdout/tune per-song stats pickled to scratch; val never written."""
import sys, os, pickle, json
sys.path.insert(0, "experiments/heur_opt")
import kit
from multiprocessing import get_context
def main():
    split = sys.argv[1]
    root = os.path.abspath("experiments/heur_opt")
    out = {}
    for name, f in [("v1", "base.py"), ("best", "best_r1.py")]:
        path = os.path.join(root, f)
        n = len(kit.songs(split))
        with kit.cpu_slots(3) as k:
            chunks = [list(range(i, n))[::k] for i in range(k)]
            with get_context("spawn").Pool(k) as pool:
                res = [x for p in pool.map(kit._worker, [(path, "predict", split, c) for c in chunks]) for x in p]
        res.sort(key=lambda x: x[0])
        st = [s for _, s in res]
        out[name] = st
        r = kit.aggregate(st)
        print(split, name, r["f1"], r["one_tom_f1"], r["lane_f1"], {c: v["f1"] for c, v in r["per_class"].items()}, r["violations_per_100"], flush=True)
    if split != "val":
        d = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_repro"
        os.makedirs(d, exist_ok=True)
        pickle.dump(out, open(f"{d}/{split}.pkl", "wb"))
    if split == "holdout":
        import numpy as np
        rng = np.random.default_rng(0)
        N = len(out["v1"])
        def f1(st, idx):
            cc = sum(st[i]["cc"] for i in idx); return kit.micro_f1(cc)
        d = []
        for _ in range(1000):
            idx = rng.integers(0, N, N)
            d.append(f1(out["best"], idx) - f1(out["v1"], idx))
        print("boot delta", np.percentile(d, [2.5, 97.5]), np.mean(d))

if __name__ == '__main__':
    main()
