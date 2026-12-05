"""Score what we already have (chart-trained models, heuristics) against true instruments on MDB Drums."""
import importlib.util
import json
import os
import sys

sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/heur_opt")
import numpy as np

import mdb
from chartgen import config


def load_py(path):
    spec = importlib.util.spec_from_file_location("m_" + os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return mod.predict


if __name__ == "__main__":
    import torch
    from common import decode_fast, predict
    from chartgen.model import load
    out = {}
    for cond in ("sep", "clean"):
        trs = mdb.tracks(cond)
        print(f"== {cond}: {len(trs)} tracks, {sum(t.seconds for t in trs) / 60:.1f} min")
        for name, f in (("heuristic v1", "experiments/heur_opt/base.py"), ("heuristic round 1", "experiments/heur_opt/best_r1.py")):
            pr = load_py(os.path.abspath(f))
            r = mdb.score({t.name: pr(t) for t in trs}, cond); out[f"{name} [{cond}]"] = r
            print(mdb.summary(name, r), flush=True)
        for name, ck in (("SFT 358 songs", "sft.pt"), ("GRPO v1 358 songs", str(config.DATA_ROOT / "experiments/rl_grpo_fix/v1_best.pt")),
                         ("SFT 2,193 songs", "sft_big.pt"), ("GRPO v1 2,193 songs", str(config.DATA_ROOT / "experiments/big_run/v1_best.pt"))):
            m, c = load(ck, "mps")
            th = np.asarray(c["thresholds"], np.float32)
            r = mdb.score({t.name: decode_fast(predict(m, t.feats, "mps"), th) for t in trs}, cond); out[f"{name} [{cond}]"] = r
            print(mdb.summary(name, r), flush=True)
            if "GRPO v1 358" in name:
                print("   cymbal confusion (rows ref hihat/ride/crash; cols pred hihat/ride/crash/none):", r["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"])
                print("   per class:", json.dumps(r["per_class"]))
    (config.DATA_ROOT / "instruments" / "mdb_baselines.json").write_text(json.dumps(out, indent=1))
