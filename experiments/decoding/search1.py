import sys, time, json; sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/decoding")
import numpy as np
from common import Corpus, load_val_probs, logger
import decoder as D
log = logger("decoding"); c = Corpus()
P = load_val_probs("base_sft", c)
def run(tag, space, **kw):
    t = time.time(); r = D.report(P, space, **kw)
    log(f"[sft] {tag}: f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} kick_speed {r['kick_speed_per_100']:.2f} per_class {r['per_class']} ({time.time()-t:.0f}s)")
    return r
base = {"gap_kick": [0.0], "gap_hand": [0.0], "modes": ["indep"]}
run("micro, kick gap", {**base, "gap_kick": D.DEFAULT_SPACE["gap_kick"]})
run("micro, kick+hand gap", {**base, "gap_kick": D.DEFAULT_SPACE["gap_kick"], "gap_hand": D.DEFAULT_SPACE["gap_hand"]})
run("micro, lane modes", {**base, "modes": ["indep", "max", "sum"]})
r = run("micro, full default space", {})
log(json.dumps(r["params"]))
for g in [{"smooth": 0.7}, {"smooth": 1.0}, {"radius": 1}, {"radius": 3}, {"radius": 4}]:
    run(f"micro, kick gap, g={g}", {**base, "gap_kick": D.DEFAULT_SPACE["gap_kick"]}, g_space=[g])
