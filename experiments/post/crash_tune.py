"""Tune the recovery rule (b) and section-aware rule (c) on tune_small; objective = overall F1 with b/g cymbals + low toms merged."""
import sys, json, itertools; sys.path.insert(0, "experiments/post")
from crash_eval_lib import *
S = prepare("tune_small")
bs, bm = counts(S, [sg["base"] for sg in S]); B0 = summary(bs, bm); print("base", B0)
def ev(p):
    o = run_stage(S, p); s, m = counts(S, o); r = summary(s, m); r["added"] = sum(map(len, o)) - sum(len(sg["base"]) for sg in S); return r
res = []
base = PC.PARAMS
print("== (b) grid")
for score, lo, bias in itertools.product(("any", "g", "max"), np.arange(0.30, 0.86, 0.05), (0.7, 1.0, 1.4)):
    p = with_(base, score=score, lo=round(float(lo), 2), bias=bias, floor=0.15, sec_on=False)
    r = ev(p); res.append(("b", score, round(float(lo), 2), bias, r))
best = max(res, key=lambda x: x[4]["f1_merged"])
for x in sorted(res, key=lambda x: -x[4]["f1_merged"])[:12]:
    print(x[:4], x[4]["f1_merged"], x[4]["f1_strict"], x[4]["cym_bg_PRF"], x[4]["added"])
print("best b", best[:4])
print("== finer bias at best (score, lo)")
bb = []
for bias in (0.4, 0.5, 0.6, 0.7, 0.85, 1.0, 1.2, 1.4, 1.7, 2.0, 3.0):
    p = with_(base, score=best[1], lo=best[2], bias=bias, sec_on=False); r = ev(p); bb.append((bias, r)); print(bias, r["f1_merged"], r["f1_strict"], r["crash_strict_PRF"], r["ride_strict_PRF"], r["added"])
print("== (c) section-aware: lo is the normal bar (>=best lo), lo_sec lower")
resc = []
for lo, lo_sec, max_tk, min_sub, rad in itertools.product((best[2], round(best[2] + 0.1, 2), round(best[2] + 0.2, 2), 2.0), (0.25, 0.30, 0.35, 0.40, 0.45), (0, 2, 5), (3, 6, 10), (2.0, 4.0)):
    if lo_sec >= lo: continue
    p = with_(base, score=best[1], lo=lo, bias=best[3], sec_on=True, sec_lo_sec=lo_sec, sec_max_tk=max_tk, sec_min_sub=min_sub, sec_radius_s=rad)
    r = ev(p); resc.append((lo, lo_sec, max_tk, min_sub, rad, r))
for x in sorted(resc, key=lambda x: -x[5]["f1_merged"])[:12]:
    print(x[:5], x[5]["f1_merged"], x[5]["f1_strict"], x[5]["cym_bg_PRF"], x[5]["added"])
json.dump({"base": B0, "best_b": [best[1], best[2], best[3], best[4]], "best_c": sorted(resc, key=lambda x: -x[5]["f1_merged"])[:5]},
          open(OUT_ if False else "/Volumes/maxone/chartgen/post/crash/tune_results.json", "w"), indent=1, default=float)
