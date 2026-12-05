"""Score existing checkpoints with the shared harness and save their val probs for ensembling."""
import json, sys, time
sys.path.insert(0, "experiments")
from common import Corpus, full_report, save_val_probs, val_preds, write_result, gpu_slot
from chartgen.model import load, DrumPolicy

c = Corpus()
out = {}
with gpu_slot():
    for name, mk in [("sft", lambda: load("sft.pt", "mps")[0]), ("rl", lambda: load("rl.pt", "mps")[0]),
                     ("adtof_init", lambda: DrumPolicy().to("mps"))]:
        t = time.time()
        preds = val_preds(mk(), c, "mps")
        t1 = time.time()
        r = full_report(preds)
        save_val_probs(f"base_{name}", preds)
        out[name] = r
        print(name, json.dumps(r), f"predict {t1-t:.0f}s score {time.time()-t1:.0f}s", flush=True)
write_result("baselines", out)
