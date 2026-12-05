"""Fine tuning of rule A (bare + lattice) on tune_small only: bar, min_gap, lattice tolerance, kmax, min_run, w/ human gap stats."""
import sys, json, pickle
sys.path.insert(0, "experiments/post")
import numpy as np
import hyst_sim as S
T, gaps = pickle.load(open(S.OUT / "table_tune_small.pkl", "rb"))
print("human green gaps (tune_small, n=%d): fraction below" % len(gaps), {x: round(float((gaps < x).mean()), 4) for x in (0.05, 0.08, 0.1, 0.15, 0.2, 0.3)})
S_ = S.prepare("tune_small"); base = S.run(S_, None); res = {}
def go(name, **kw):
    kw.setdefault("rules", [{"need": ["bare", "lattice"], "lo": 0.30}])
    r = S.run(S_, S.with_(**kw)); res[name] = r
    print(f"{name:34s} dM {r['f1_merged']-base['f1_merged']:+.5f} dS {r['f1_strict']-base['f1_strict']:+.5f} add {r['add']} green {r['add_green']/max(1,r['add']):.3f} bg {r['add_bg']/max(1,r['add']):.3f}", flush=True)
for g in (0.10, 0.15, 0.20, 0.30, 0.45): go(f"min_gap {g}", min_gap=g)
for lo in (0.22, 0.25, 0.28, 0.30, 0.32, 0.35): go(f"lo {lo}", rules=[{"need": ["bare", "lattice"], "lo": lo}])
for k in (1, 2, 3, 4, 6): go(f"kmax {k}", kmax=k)
for ta in (0.03, 0.06, 0.10): go(f"tol_abs {ta}", tol_abs=ta)
for mr in (2, 3): go(f"min_run {mr}", min_run=mr)
for pm in (0.2, 0.3, 0.5): go(f"pmin {pm}", pmin=pm)
for fl in (0.10, 0.15, 0.20): go(f"floor {fl}", floor=fl)
json.dump(res, open(S.OUT / "tune2_results.json", "w"), indent=1)
