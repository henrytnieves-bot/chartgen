"""Variant (defined after seeing variant 1 fail; reported, not selected on MDB): keep the model's hi-hat/blue-vs-yellow decision,
only decide ride vs crash for model hits on pad 5 or 7 by argmax(E_ride, E_crash) of the DrumSep stems in [t-10ms, t+80ms]."""
import sys, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np, mdb
from chartgen import config
from chartgen.events import Events
from common import decode_fast, predict
from chartgen.model import load
from drumsep_eval import SD, cums, energy, POST_C
trs = mdb.tracks("sep"); m, c = load(str(config.DATA_ROOT / "experiments/rl_grpo_fix/v1_best.pt"), "cpu"); th = np.asarray(c["thresholds"], np.float32)
P = {}
for tr in trs:
    cs = cums(np.load(SD / f"{tr.name}.npz")["stems"]); ev = decode_fast(predict(m, tr.feats, "cpu"), th); p = ev.pads.copy()
    k = np.isin(p, [5, 7])
    if k.any():
        E = energy(cs, ev.times[k], POST_C)[:, [4, 5]]; p[k] = np.where(E.argmax(1) == 0, 5, 7)
    P[tr.name] = Events(ev.times, p, ev.probs)
r = mdb.score(P, "sep"); print(mdb.summary("ride/crash only", r)); print(json.dumps(r["per_class"]), r["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"])
(config.DATA_ROOT / "instruments/drumsep/drumsep_eval2.json").write_text(json.dumps(r, indent=1))
