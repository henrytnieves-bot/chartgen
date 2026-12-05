"""Run one dual_model_subtract setting through the benchmark.  .venv/bin/python experiments/kitsep/dms_tune.py <name> '<json cfg>' <split> [limit]
Stems cached under stems/dms_<name>/<split>; results/dms_<name>_<split>.json.  Combiner only (stage caches must exist)."""
import sys, json, time
sys.path.insert(0, "experiments/kitsep")
import bench, cand_dual_model_subtract as C
from types import SimpleNamespace
name, cfg, split = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else None
mod = SimpleNamespace(NAME=f"dual_model_subtract {name} {cfg}", USES_GPU=False, separate_kit=lambda w, d, **kw: C.combine(C.stages(w, d), cfg))
key = f"dms_{name}"; metas = bench.load_items(split)[:limit]; items = []
for m in metas:
    r = bench.run_item(mod, key, split, m, "cpu"); items.append(r)
    print(key, m["id"], r["rejection_item"]["rej_unmasked_db"], f"sisdr {r['sisdr_clean']:.1f}->{r['sisdr_perc']:.1f} fp/min {r['fp_perc_per_min']:.1f}/{r['fp_clean_per_min']:.1f}", flush=True)
agg = bench.aggregate(key, split, items, metas, mod.NAME)
out = bench.ROOT / "results" / f"{key}_{split}{'' if limit is None else f'_limit{limit}'}.json"; json.dump(agg, open(out, "w"), indent=1); print("wrote", out)
