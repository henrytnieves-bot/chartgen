import sys, time; sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/decoding")
import numpy as np
from common import Corpus, load_val_probs, full_report, THRESH_GRID
import decoder as D
c = Corpus()
P = load_val_probs("base_sft", c)
base = {"w": [[1.0]], "gap_kick": [0.0], "gap_hand": [0.0], "modes": ["indep"], "grid": THRESH_GRID}
t = time.time(); r = D.report(P, base, objective="class"); print("repro per-class obj", round(r["f1"],4), round(r["honest_f1"],4), time.time()-t)
r = D.report(P, base, objective="unit"); print("unit obj", round(r["f1"],4), round(r["honest_f1"],4))
t = time.time(); r = D.report(P, base, objective="micro"); print("micro obj harness grid", round(r["f1"],4), round(r["honest_f1"],4), r["per_class"], time.time()-t)
r = D.report(P, {**base, "grid": D.GRID}, objective="micro"); print("micro obj fine grid", round(r["f1"],4), round(r["honest_f1"],4))
