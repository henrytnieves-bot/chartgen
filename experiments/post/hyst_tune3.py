"""Tune the optional self-supported-run rule (hat-replacing) on tune_small only, alone and with rule A.  Also prints Hook 4:00-4:20 recovery."""
import sys, json
sys.path.insert(0, "experiments/post")
import hyst_sim as S
from chartgen import post_crashrun as H
S_ = S.prepare("tune_small"); base = S.run(S_, None); res = {}
A = {"need": ["bare", "lattice"], "lo": 0.30}
for n in (4, 5, 6, 8):
    for rl in (0.35, 0.40):
        r = S.run(S_, S.with_(rules=[A, {"need": ["selfrun"], "lo": rl}], run_n=n, run_lo=rl)); res[f"n{n} run_lo{rl}"] = r
        print(f"A+selfrun n={n} run_lo={rl}: dM {r['f1_merged']-base['f1_merged']:+.5f} dS {r['f1_strict']-base['f1_strict']:+.5f} add {r['add']} green {r['add_green']}/{r['add']} bg {r['add_bg']}/{r['add']} rep hat {r['rep_y']} ride {r['rep_b']}", flush=True)
json.dump(res, open(S.OUT / "tune3_results.json", "w"), indent=1)
