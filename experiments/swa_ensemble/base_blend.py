import json, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/swa_ensemble")
from common import Corpus, load_val_probs, full_report, logger
from ens import avg, blend_report
log = logger("swa_ensemble")
c = Corpus()
B = {k: load_val_probs(f"base_{k}", c) for k in ("sft", "rl", "adtof_init")}
for combo in [("sft", "rl"), ("sft", "adtof_init"), ("sft", "rl", "adtof_init")]:
    mem = [B[k] for k in combo]
    t = time.time()
    r = full_report(avg(mem))
    log(f"uniform {combo}: f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} {json.dumps(r['per_class'])}")
    r = blend_report(mem, step=0.25 if len(mem) == 3 else 0.1)
    log(f"perclass-blend {combo}: f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} {json.dumps(r['per_class'])} W {r['W']} ({time.time()-t:.0f}s)")
