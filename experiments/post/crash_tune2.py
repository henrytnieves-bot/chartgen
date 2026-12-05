"""Tune rule (b) = generic p_any bar OR bare-hit green bar on p_g, on tune_small."""
import sys, json, itertools; sys.path.insert(0, "experiments/post")
from crash_eval_lib import *
S = prepare("tune_small")
def ev(p):
    o = run_stage(S, p); s, m = counts(S, o); r = summary(s, m); r["added"] = sum(map(len, o)) - sum(len(sg["base"]) for sg in S); return r
base = with_(PC.PARAMS, score="any", lo=0.65, bias=1.0)
print("b only", ev(base))
res = []
for score, lo, lb, pd, bias in itertools.product(("any",), (0.65, 0.7, 0.75, 0.8, 2.0), (0.20, 0.25, 0.30, 0.35, 0.40, 0.45), (0.05, 0.1, 0.2), (1.0,)):
    p = with_(base, score=score, lo=lo, bias=bias, bare_on=True, bare_pdrum=pd, bare_lo_bare=lb); r = ev(p); res.append((score, lo, lb, pd, r))
for x in sorted(res, key=lambda x: -x[4]["f1_merged"])[:14]:
    print(x[:4], x[4]["f1_merged"], x[4]["f1_strict"], x[4]["cym_bg_PRF"], x[4]["crash_strict_PRF"], x[4]["added"])
json.dump([(*x[:4], x[4]) for x in sorted(res, key=lambda x: -x[4]["f1_merged"])[:20]], open("/Volumes/maxone/chartgen/post/crash/tune3_results.json", "w"), indent=1, default=float)
