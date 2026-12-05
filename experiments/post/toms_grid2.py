"""Grid 2: position-dependent bars, tie variants. tune_small. compact output."""
import json, itertools, dataclasses, sys
import toms_eval as E, toms_lib as L
from chartgen import post_toms as PT
base = {k: E.evaluate(k, "tune_small")[0] for k in "AB"}
rows = []
def run(**kw):
    prm = dataclasses.replace(PT.PARAMS, **kw); row = {"kw": kw}
    for k in "AB": row[k] = E.evaluate(k, "tune_small", prm)[0]
    rows.append(row)
    print(" ".join(f"{a}={b}" for a, b in kw.items()), "|", " | ".join(f"{k}: sh {row[k]['share']:.3f} f1 {row[k]['f1']-base[k]['f1']:+.4f} f1m {row[k]['f1m']-base[k]['f1m']:+.4f} tomF1 {row[k]['tomf1']-base[k]['tomf1']:+.4f} tomF1m {row[k]['tomf1m']-base[k]['tomf1m']:+.4f}" for k in "AB"), flush=True)
mode = sys.argv[1]
if mode == "tie":
    for tie, un, ph in ((0, True, True), (0.1, False, True), (0.1, False, False), (0.1, True, True), (0.1, True, False), (0.2, False, True)):
        run(both_min=0.1, both_min_edge=0.1, both_min_iso=0.1, both_gap=0.4, tie=tie, use_next=un, prefer_high=ph)
if mode == "pos":
    for bm, be, bi, bg in itertools.product((0.1, 0.2, 0.3), (0.0, 0.1, 0.2), (-0.1, 0.0, 0.1), (0.2, 0.4)):
        run(both_min=bm, both_min_edge=be, both_min_iso=bi, both_gap=bg, tie=0.0)
json.dump({"base": base, "rows": rows}, open(L.OUT / f"grid2_{mode}.json", "w"), indent=1)
