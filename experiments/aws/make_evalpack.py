"""Features of the evaluation sets of experiments/capacity/size_eval.py (val31, tune150, MDB sep, ENST sep; chart60 is size/tr60_x.npy), so the
forward passes can run on the cloud GPU and only scoring happens locally. Usage:
  CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big .venv/bin/python experiments/aws/make_evalpack.py"""
import sys, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/capacity")
import numpy as np
from pathlib import Path
from size_common import get_corpus, splits
import mdb, enst
B = Path("/Volumes/maxone/chartgen/aws/bundle/eval"); B.mkdir(parents=True, exist_ok=True)
c = get_corpus(); chart60, tune150, monitor = splits(c)

def pack(name, feats_list, dtype):
    offs, o = [], 0
    for f in feats_list: offs.append((o, len(f))); o += len(f)
    x = np.zeros((o, 84), dtype)
    for (a, l), f in zip(offs, feats_list): x[a:a + l] = f
    np.save(B / f"{name}_x.npy", x); np.save(B / f"{name}_offs.npy", np.array(offs, np.int64)); print(name, len(offs), o, x.dtype, flush=True)

pack("val", [np.asarray(c.feats[s["start"]:s["start"] + s["len"]]) for s in c.val], np.float16)
pack("tune150", [np.asarray(c.feats[c.train[i]["start"]:c.train[i]["start"] + c.train[i]["len"]]) for i in tune150], np.float16)
mtr = mdb.tracks("sep"); etr = enst.tracks("sep")
print("mdb feats dtype", mtr[0].feats.dtype, "enst", etr[0].feats.dtype)
pack("mdb", [t.feats for t in mtr], mtr[0].feats.dtype); pack("enst", [t.feats for t in etr], etr[0].feats.dtype)
json.dump({"val_md5": [s["md5"] for s in c.val], "tune150_idx": tune150, "chart60_idx": chart60, "mdb": [t.name for t in mtr], "enst": [t.name for t in etr]},
          open(B / "names.json", "w"))
