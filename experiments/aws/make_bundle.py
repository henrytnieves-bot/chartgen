"""Build the data bundle for the AWS (SageMaker) capacity runs. Local, CPU only. Usage:
  CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big .venv/bin/python experiments/aws/make_bundle.py
Writes /Volumes/maxone/chartgen/aws/bundle/{size,fit}/... The data is for the user's own private S3 bucket only (never redistributed)."""
import sys, json, shutil
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/capacity")
import numpy as np, torch
from pathlib import Path
B = Path("/Volumes/maxone/chartgen/aws/bundle"); (B / "size").mkdir(parents=True, exist_ok=True); (B / "fit").mkdir(parents=True, exist_ok=True)
from size_common import get_corpus, splits, RELABEL

def pack(prefix, cache, songs, extra=None):
    offs, o = [], 0
    for s in songs: offs.append((o, s["len"])); o += s["len"]
    x = np.zeros((o, 84), np.float16); y2 = np.zeros((o, 8), np.uint8); mk = np.zeros((o, 8), np.uint8)
    for (a, l), s in zip(offs, songs):
        g = slice(s["start"], s["start"] + s["len"])
        x[a:a + l] = cache.feats[g]; y2[a:a + l] = cache.y2[g]; mk[a:a + l] = cache.mask[g]
    np.save(f"{prefix}_x.npy", x); np.save(f"{prefix}_y2.npy", y2); np.save(f"{prefix}_mask.npy", mk); np.save(f"{prefix}_offs.npy", np.array(offs, np.int64))
    if extra is not None:
        e = np.zeros((o, 84), np.float16)
        for (a, l), s in zip(offs, songs): e[a:a + l] = extra(s)
        np.save(f"{prefix}_mix.npy", e)
    print(prefix, len(songs), "songs", o, "frames", flush=True)

c = get_corpus(); chart60, tune150, monitor = splits(c)
np.save(B / "size/monitor_idx.npy", np.array(monitor, np.int64))
pack(str(B / "size/mon"), c, [c.train[i] for i in monitor]); pack(str(B / "size/tr60"), c, [c.train[i] for i in chart60])
for n in ("sub_feats", "sub_mask", "sub_offs", "sub_y2_O"):
    if not (B / f"size/{n}.npy").exists(): shutil.copy(RELABEL / f"{n}.npy", B / f"size/{n}.npy")
sel = json.load(open("/Volumes/maxone/chartgen/capacity/fit/selection.json"))
pack(str(B / "fit/chart"), c, [c.train[d["idx"]] for d in sel["chart"]],
     extra=lambda s: np.load(f"/Volumes/maxone/chartgen/capacity/fit/mix_feats/{s['md5']}.npy"))
from icache import ICache
ic = ICache(); pack(str(B / "fit/egmd"), ic, [ic.train[d["idx"]] for d in sel["egmd"]])
ck = torch.load("/Volumes/maxone/chartgen/checkpoints/sft_big.pt", map_location="cpu", weights_only=False)
torch.save(ck["state_dict"], B / "fit/sft_big_state.pt")
print("done")
