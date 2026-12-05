"""Tune the support form and numbers on tune_small only (chart F1 of the stage in isolation, checkpoint B, chart grid).
usage: hyst_tune.py -> /Volumes/maxone/chartgen/post/hyst/tune_results.json"""
import sys, json, itertools
sys.path.insert(0, "experiments/post")
import hyst_sim as S
S_ = S.prepare("tune_small")
base = S.run(S_, None); print("off", base["f1_merged"], base["f1_strict"], flush=True)
res = {"off": base}
def go(name, **kw):
    r = S.run(S_, S.with_(**kw)); r["dm"] = round(r["f1_merged"] - base["f1_merged"], 5); r["ds"] = round(r["f1_strict"] - base["f1_strict"], 5)
    res[name] = r
    print(f"{name:52s} dM {r['dm']:+.5f} dS {r['ds']:+.5f} add {r['add']:5d} green {r['add_green']/max(1,r['add']):.3f} bg {r['add_bg']/max(1,r['add']):.3f} rep y/b {r['rep_y']}/{r['rep_b']}", flush=True)
for lo in (0.25, 0.30, 0.35, 0.40):
    for form in (["lattice"], ["prox"], ["kind"], ["bare"], ["bare", "kind"], ["bare", "lattice"], ["bare", "prox"], ["nohat", "lattice"], ["nohat", "kind"], ["nohat", "bare"]):
        go(f"{'+'.join(form)} lo{lo}", rules=[{"need": form, "lo": lo}])
for lo in (0.20, 0.25, 0.30, 0.35):
    for run in (3, 4):
        go(f"lattice run>={run} lo{lo}", rules=[{"need": ["lattice"], "lo": lo}], min_run=run)
        go(f"nohat+lattice run>={run} lo{lo}", rules=[{"need": ["nohat", "lattice"], "lo": lo}], min_run=run)
for lo in (0.25, 0.30, 0.35, 0.40, 0.44):  # plain lower threshold
    r = S.run(S_, None, th_low=lo); r["dm"] = round(r["f1_merged"] - base["f1_merged"], 5); r["ds"] = round(r["f1_strict"] - base["f1_strict"], 5)
    res[f"threshold {lo}"] = r; print(f"{'plain g threshold ' + str(lo):52s} dM {r['dm']:+.5f} dS {r['ds']:+.5f} notes {r['notes'] - base['notes']:+d} crashPRF {r['crash_PRF']}", flush=True)
json.dump(res, open(S.OUT / "tune_results.json", "w"), indent=1)
