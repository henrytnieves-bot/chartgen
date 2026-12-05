"""Reviewer's independent checks (run after run_mini_test.sh): .venv/bin/python experiments/aws/full/review_checks.py"""
import json, sys, re, unicodedata, tarfile, gzip, shutil, io, os
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from chartgen.dataset import frame_targets, split_records
R = Path("/Volumes/maxone/chartgen/aws/full_test"); C = R / "cache_bias"; P = Path("/Volumes/maxone/chartgen/processed")
songs = json.load(open(C / "songs.json")); rep = json.load(open(C / "split_report.json")); bias = rep["bias"]
F, Y, M = (np.load(C / f"{k}.npy", mmap_mode="r") for k in ("feats", "y2", "mask"))
# 1. independent labels for 5 cached songs of different splits, straight from the .npz + index sync offsets
idx = {json.loads(l)["md5"]: json.loads(l) for l in open(P / "index.jsonl")}
pick = [s for sp in ("val31", "train", "train", "tune60", "val200") for s in [next(x for x in songs if x["split"] == sp and x["start"] >= 0 and x["md5"] not in {"a" * 32})]][:5]
seen = set(); pick = []
for sp in ("val31", "train", "tune60", "val200"):
    for s in songs:
        if s["split"] == sp and s["start"] >= 0 and s["md5"] not in seen and len([p for p in pick if p["split"] == sp]) < (2 if sp == "train" else 1): pick.append(s); seen.add(s["md5"])
for s in pick:
    z = np.load(P / f"{s['md5']}.npz"); sh = idx[s["md5"]]["sync"]["offset"] - bias
    t = z["expert_times"] + sh; k = z["kick2x"] + sh if "kick2x" in z.files else np.zeros(0); T = z["feats"].shape[0]
    y, mk = frame_targets(t, z["expert_pads"], k, T)
    o = s["start"]; assert T == s["len"]
    assert np.array_equal(Y[o:o + T], np.round(y * 2).astype(np.uint8)) and np.array_equal(M[o:o + T], mk.astype(np.uint8)) and np.array_equal(F[o:o + T], z["feats"]), s["md5"]
    # also the reference built independently per Corpus.ref semantics
    R_ = np.load(C / "eval_refs.npz")
    if s["split"] != "train": assert np.allclose(R_[s["md5"] + "_t"], t) and np.array_equal(R_[s["md5"] + "_p"], z["expert_pads"].astype(np.int8)) and np.allclose(R_[s["md5"] + "_k"], k)
print("CHECK1 independent labels/feats/eval_refs equal for", [(s["split"], s["md5"][:6]) for s in pick])
# 2. leakage with an independent, stricter normaliser (ascii letters+digits only)
sn = lambda a: re.sub(r"[^a-z0-9]", "", re.sub(r"<[^>]*>", "", unicodedata.normalize("NFKD", str(a or "")).lower()))
kk = lambda s: (sn(s["artist"]), sn(s["name"]))
val = {kk(s) for s in songs if s["split"] in ("val31", "val200")}
leak = [s["md5"] for s in songs if s["split"] in ("train", "tune60") and kk(s) in val]
print("CHECK2 train/tune60 charts whose stricter key equals a val key:", leak)
gv = {s["groupId"] for s in songs if s["split"] in ("val31", "val200") and s["groupId"] is not None}
print("CHECK2b train/tune60 charts sharing groupId with val:", [s["md5"] for s in songs if s["split"] in ("train", "tune60") and s["groupId"] in gv])
print("CHECK2c dropped:", {s["md5"][:6]: s.get("dup_reason") for s in songs if s["split"] == "dropped_dup"})
assert not leak
# 3. val31 equals split_records
old = [{"md5": s["md5"], "groupId": s["groupId"]} for s in songs if s["origin"] == "old"]
assert sorted(r["md5"] for r in split_records(old)[1]) == sorted(s["md5"] for s in songs if s["split"] == "val31")
fz = json.load(open("/Volumes/maxone/chartgen/val_frozen.json")); allok = [r for r in idx.values() if r["status"] == "ok"]
print("CHECK3 full local set: split_records val count", len(split_records(allok)[1]), "frozen md5", len(fz["md5"]))
# 4. gz-compressed shard tars + fake boto3 upload (build twice into two dirs)
G = R / "review" / "in_gz"; shutil.rmtree(G, ignore_errors=True); (G / "d").mkdir(parents=True)
for f in (R / "in").rglob("*.tar"):
    with open(f, "rb") as a, gzip.open(G / "d" / (f.name + ".gz"), "wb", 1) as b: shutil.copyfileobj(a, b)
for f in (G / "d").glob("*.tar.gz"): f.rename(f.with_suffix(""))        # keep .tar name but gzip content (tarfile r:* autodetects)
print("CHECK4 gz inputs ready", sorted(x.name for x in (G / "d").iterdir()))
