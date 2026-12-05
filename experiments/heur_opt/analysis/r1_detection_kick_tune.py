import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kit
from r1_detection_kick2 import thin
from r1_detection_kick import make_pred
sl = kit.songs("tune")
for ph, ml, g in (("first", 3, .15), ("strong", 4, .15)):
    r = kit.evaluate(make_pred(thin(ph, ml, g), g), sl); k = r["per_class"]["kick"]
    print(ph, ml, g, f"f1 {r['f1']:.4f} one_tom {r['one_tom_f1']:.4f} lane {r['lane_f1']:.4f} kick {k['f1']:.3f} p{k['p']:.3f} r{k['r']:.3f}", flush=True)
