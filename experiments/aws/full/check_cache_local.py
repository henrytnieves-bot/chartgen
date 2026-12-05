"""Mini-test check: compare a cache from build_cache_cloud.py with the local cache_big (experiments/common.Corpus format) and with
dataset.split_records. Usage: .venv/bin/python experiments/aws/full/check_cache_local.py <new cache dir> [cache_big dir]"""
import sys, json, pickle
from pathlib import Path
import numpy as np
from chartgen.dataset import split_records
_a = [x for x in sys.argv[1:] if not x.startswith("--")]; N = Path(_a[0]); B = Path(_a[1] if len(_a) > 1 else "/Volumes/maxone/chartgen/cache_big")
songs = json.load(open(N / "songs.json")); F, Y, M = (np.load(N / f"{k}.npy", mmap_mode="r") for k in ("feats", "y2", "mask"))
big = pickle.load(open(B / "songs.pkl", "rb")); bs = {s["md5"]: s for s in big["songs"]}
BF, BY, BM = (np.load(B / f"{k}.npy", mmap_mode="r") for k in ("feats", "y2", "mask"))
R = np.load(N / "eval_refs.npz"); rj = json.load(open(N / "eval_refs.json")); E = np.load(N / "events_all.npz")
nf = ny = nm = ne = nk = 0; nsong = 0; bad = []; frames_y_diff = 0; frames = 0; nref = 0
cached = [s for s in songs if s["start"] >= 0]
for i, s in enumerate(cached):
    b = bs.get(s["md5"]);
    if b is None: continue
    nsong += 1; o, l, bo = s["start"], s["len"], b["start"]; assert l == b["len"]
    eq_f = np.array_equal(F[o:o + l], BF[bo:bo + l]); eq_y = np.array_equal(Y[o:o + l], BY[bo:bo + l]); eq_m = np.array_equal(M[o:o + l], BM[bo:bo + l])
    nf += eq_f; ny += eq_y; nm += eq_m; frames += l; frames_y_diff += int((Y[o:o + l] != BY[bo:bo + l]).any(1).sum())
    a, z = E["offs"][i], E["offs"][i + 1]; assert E["md5"][i] == s["md5"]
    eq_e = np.array_equal(E["times"][a:z], b["expert_times"]) and np.array_equal(E["pads"][a:z], b["expert_pads"]) and np.array_equal(E["k2"][E["k2offs"][i]:E["k2offs"][i + 1]], np.asarray(b["kick2x"], float))
    ne += eq_e
    if s["md5"] + "_t" in R.files:
        nref += 1; nk += int(np.array_equal(R[s["md5"] + "_t"], b["expert_times"]) and np.array_equal(R[s["md5"] + "_p"], b["expert_pads"]) and np.array_equal(R[s["md5"] + "_k"], np.asarray(b["kick2x"], float)))
    if not (eq_f and eq_y and eq_m): bad.append(s["md5"])
print(f"songs compared with cache_big: {nsong}; feats identical {nf}; y2 identical {ny}; mask identical {nm}; events (all) identical {ne}; eval_refs (t,p,kick2x) identical {nk}/{nref}")
print(f"frames with any y2 difference: {frames_y_diff}/{frames}; bias new {json.load(open(N / 'meta.json'))['bias']:.6f} vs cache_big {big['bias']:.6f}")
# val31 vs split_records over the old songs
old_ok = [{"md5": s["md5"], "groupId": s["groupId"]} for s in songs if s["origin"] == "old"]
tr, va = split_records(old_ok)
print(f"val31: split_records over old songs -> {len(va)}; cache split val31 -> {sum(s['split'] == 'val31' for s in songs)}; same set: {sorted(r['md5'] for r in va) == sorted(s['md5'] for s in songs if s['split'] == 'val31')}")
# key leakage checks
keys = {sp: {s["key"] for s in songs if s["split"] == sp} for sp in ("val31", "val200", "train", "tune60", "dropped_dup")}
print("train∩val31 keys", len(keys["train"] & keys["val31"]), "train∩val200", len(keys["train"] & keys["val200"]), "tune60∩val", len(keys["tune60"] & (keys["val31"] | keys["val200"])), "val200∩val31", len(keys["val200"] & keys["val31"]))
print("val200 all new:", all(s["origin"] == "new" for s in songs if s["split"] == "val200"), "; val200 keys unique:", len([s for s in songs if s["split"] == "val200"]) == len(keys["val200"]))
if nf != nsong or nm != nsong or (ny != nsong and "--allow-y" not in sys.argv): sys.exit(1)
