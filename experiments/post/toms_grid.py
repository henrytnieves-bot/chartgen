"""Grid over (both_min, both_gap, tie, use_margin) on tune_small for A and B. -> OUT/grid_tune_small.json"""
import json, itertools, dataclasses
import toms_eval as E, toms_lib as L
from chartgen import post_toms as PT
res = {}
base = {k: E.evaluate(k, "tune_small")[0] for k in "AB"}
for k in "AB": print(k, "base", {a: round(b, 4) for a, b in base[k].items()})
for um in (True, False):
  for bm, bg, tie in itertools.product((-0.2, -0.1, 0.0, 0.1, 0.2, 0.3), (0.05, 0.1, 0.2, 0.4, 1.0), (0.0, 0.1)):
    prm = dataclasses.replace(PT.PARAMS, both_min=bm, both_gap=bg, tie=tie, use_margin=um)
    row = {}
    for k in "AB":
        r = E.evaluate(k, "tune_small", prm)[0]; row[k] = r
    res[f"um{int(um)}_bm{bm}_bg{bg}_tie{tie}"] = row
    print(f"um{int(um)} bm{bm:5} bg{bg:4} tie{tie:4} | " + " | ".join(f"{k}: share {row[k]['share']:.3f} f1 {row[k]['f1']-base[k]['f1']:+.4f} f1m {row[k]['f1m']-base[k]['f1m']:+.4f} tomf1m {row[k]['tomf1m']-base[k]['tomf1m']:+.4f}" for k in "AB"), flush=True)
(L.OUT / "grid_tune_small.json").write_text(json.dumps({"base": base, "grid": res}, indent=1))
