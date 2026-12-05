"""Score the existing checkpoints / heuristics against true instruments on ENST-Drums (same as mdb_baselines.py)."""
import json
import os
import sys

sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/heur_opt")
import numpy as np

import enst
from chartgen import config
from mdb_baselines import load_py

if __name__ == "__main__":
    from common import decode_fast, gpu_slot, predict
    from chartgen.model import load
    out = {"label_counts": enst.label_counts()}
    trs_by = {c: enst.tracks(c) for c in ("sep", "clean")}
    for cond, trs in trs_by.items():
        print(f"== {cond}: {len(trs)} tracks, {sum(t.seconds for t in trs) / 60:.1f} min", flush=True)
    models = (("SFT 358 songs", "sft.pt"), ("GRPO v1 358 songs", str(config.DATA_ROOT / "experiments/rl_grpo_fix/v1_best.pt")),
              ("SFT 2,193 songs", "sft_big.pt"), ("GRPO v1 2,193 songs", str(config.DATA_ROOT / "experiments/big_run/v1_best.pt")))
    preds = {}  # (name, cond) -> {track: Events}
    for cond, trs in trs_by.items():
        for name, f in (("heuristic v1", "experiments/heur_opt/base.py"), ("heuristic round 1", "experiments/heur_opt/best_r1.py")):
            pr = load_py(os.path.abspath(f))
            preds[(name, cond)] = {t.name: pr(t) for t in trs}
    with gpu_slot(print):
        for name, ck in models:
            m, c = load(ck, "mps")
            th = np.asarray(c["thresholds"], np.float32)
            for cond, trs in trs_by.items():
                preds[(name, cond)] = {t.name: decode_fast(predict(m, t.feats, "mps"), th) for t in trs}
    for (name, cond), pr in preds.items():
        for subset in (None, "real", "midi"):
            for toms in ("collapse", "split"):
                if toms == "split" and subset is not None:
                    continue
                r = enst.score(pr, cond, subset, toms)
                key = f"{name} [{cond}" + (f", {subset}" if subset else "") + (", toms split" if toms == "split" else "") + "]"
                out[key] = r
                if toms == "collapse" and subset is None:
                    print(enst.summary(f"{name} [{cond}]", r), flush=True)
                    if "GRPO v1 358" in name:
                        print("   cymbal confusion:", r["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"])
                        print("   per class:", json.dumps(r["per_class"]))
    (config.DATA_ROOT / "instruments" / "enst_baselines.json").write_text(json.dumps(out, indent=1))
