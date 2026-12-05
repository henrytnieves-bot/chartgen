"""bench.py with split 'fresh' allowed:  bench_fresh.py --cand K --device D  (items under kitsep/bench/fresh -> symlink to verify/bench/fresh)"""
import sys, json, time, importlib, argparse
sys.path.insert(0, "experiments/kitsep")
import bench as B
ap = argparse.ArgumentParser(); ap.add_argument("--cand", required=True); ap.add_argument("--device", default="mps"); a = ap.parse_args()
mod = importlib.import_module(f"cand_{a.cand}")
metas = B.load_items("fresh")
items = []
for m in metas:
    r = B.run_item(mod, a.cand, "fresh", m, a.device); items.append(r)
    print(a.cand, m["id"], r["rejection_item"]["rej_unmasked_db"], r["fp_perc_per_min"], r["fp_clean_per_min"], flush=True)
agg = B.aggregate(a.cand, "fresh", items, metas, mod.NAME)
json.dump(agg, open(B.ROOT / "results" / f"{a.cand}_fresh.json", "w"), indent=1); print("wrote", a.cand)
