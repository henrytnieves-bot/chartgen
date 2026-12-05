"""How reproducible is the LOCAL processing against the stored .npz? (reference for judging the AWS parity numbers). Re-processes one already-processed
package into a scratch data root and compares features.   .venv/bin/python experiments/aws/parity_local.py <md5>"""
import os, sys, json
os.environ["CHARTGEN_DATA"] = "/Volumes/maxone/chartgen/aws/parity_scratch"
sys.path.insert(0, "experiments")
import numpy as np
from pathlib import Path
from chartgen import config; config.ensure_dirs()
from chartgen.dataset import process_package
from common import gpu_slot
md5 = sys.argv[1]
with gpu_slot(print):
    rec = process_package(Path(f"/Volumes/maxone/chartgen/raw/{md5}.sng"), None, keep_stem=False)
ref = np.load(f"/Volumes/maxone/chartgen/processed/{md5}.npz"); new = np.load(config.PROCESSED_DIR / f"{md5}.npz")
a, b = ref["feats"].astype(np.float32), new["feats"].astype(np.float32); e = np.abs(a - b)
print("LOCALPARITY", json.dumps({"md5": md5, "status": rec["status"], "frames": [len(a), len(b)], "feats_mean_abs": float(e.mean()), "feats_p99_abs": float(np.percentile(e, 99)),
      "feats_max_abs": float(e.max()), "feats_ref_mean": float(np.abs(a).mean()), "labels_equal": bool(all(np.array_equal(ref[k], new[k]) for k in ref.files if k.endswith("_pads") or k.endswith("_times"))),
      "sync_new": rec.get("sync")}))
