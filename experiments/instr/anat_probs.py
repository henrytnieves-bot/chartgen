"""Dump per-frame probabilities (chunked predict) for start/inst_all/inst_only on chart40, instrument dev sep, MDB sep, ENST sep.
Usage: CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/anat_probs.py <variant>"""
import sys, time, os
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from common import Corpus, gpu_slot, predict
from chartgen.model import load
from icache import ICache
import mdb, enst
from ipilot_common import OUT
V = sys.argv[1]; dev = "mps"; A = OUT.parent / "anat"; A.mkdir(exist_ok=True)
log = lambda m: print(time.strftime("%H:%M:%S"), V, m, flush=True)
if (A / f"probs_{V}.npz").exists(): sys.exit("exists")
c = Corpus(); ic = ICache()
chart40 = [c.train[i] for i in np.random.default_rng(123).choice(len(c.train), 40, replace=False)]
instdev = ic.select(ic.dev, cond="sep")
out = {}
with gpu_slot(log):
    m, ck = load("sft_big.pt" if V == "start" else str(OUT / f"{V}.pt"), dev)
    for i, s in enumerate(chart40): out[f"c40/{i}"] = predict(m, c.song_feats(s), dev)
    log("c40")
    for s in instdev: out[f"dev/{s['md5']}"] = predict(m, ic.song_feats(s), dev)
    log("dev")
    for t in mdb.tracks("sep"): out[f"mdb/{t.name}"] = predict(m, t.feats, dev)
    for t in enst.tracks("sep"): out[f"enst/{t.name}"] = predict(m, t.feats, dev)
np.savez(A / f"probs_{V}.npz", **out); log("saved")
