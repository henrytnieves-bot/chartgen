"""List the downloaded-but-unprocessed packages and pack them into ~2 GB tar shards for upload to the private bucket (processing on AWS).
Packages whose manifest length is over 16 min are not uploaded (the build rejects songs over 15 min as too_long); they are listed in skipped_too_long.json.
  .venv/bin/python experiments/aws/make_rawshards.py"""
import json, os, tarfile, sys
sys.path.insert(0, "src")
R = "/Volumes/maxone/chartgen/raw"; O = "/Volumes/maxone/chartgen/aws/rawshards"; P = "/Volumes/maxone/chartgen/processed"
recs = [json.loads(l) for l in open(f"{P}/index.jsonl")]; done = {r["md5"] for r in recs}
man = {}
for l in open("/Volumes/maxone/chartgen/manifest.jsonl"):
    c = json.loads(l); man[c["md5"]] = c
k_len = next(k for k in ("song_length", "songLength", "length") if k in next(iter(man.values())))
todo = sorted(p[:-4] for p in os.listdir(R) if p.endswith(".sng") and p[:-4] not in done)
def secs(m):
    v = man.get(m, {}).get(k_len) or 0
    return v / 1000 if v > 36000 else v
long_ = [m for m in todo if secs(m) > 16 * 60]; todo = [m for m in todo if m not in set(long_)]
json.dump([{"md5": m, "seconds": secs(m)} for m in long_], open(f"{O}/skipped_too_long.json", "w"))
json.dump({m: c.get("groupId") for m, c in man.items()}, open("experiments/aws/groups.json", "w"))
shards, cur, sz = [], [], 0
for m in todo:
    s = os.path.getsize(f"{R}/{m}.sng")
    if cur and sz + s > 2.0e9: shards.append(cur); cur, sz = [], 0
    cur.append(m); sz += s
if cur: shards.append(cur)
json.dump(shards, open(f"{O}/shards.json", "w"))
print("todo", len(todo), "skipped long", len(long_), "shards", len(shards), [len(s) for s in shards], "length key", k_len, flush=True)
# parity sample: 6 packages already processed OK locally + their reference .npz
ok = sorted(r["md5"] for r in recs if r["status"] == "ok")[:6]
with tarfile.open(f"{O}/parity.tar", "w") as t:
    for m in ok: t.add(f"{R}/{m}.sng", arcname=f"raw/{m}.sng"); t.add(f"{P}/{m}.npz", arcname=f"ref/{m}.npz")
print("parity.tar", os.path.getsize(f"{O}/parity.tar") // 2**20, "MB", flush=True)
for i, sh in enumerate(shards):
    p = f"{O}/shard_{i:02d}.tar"
    if os.path.exists(p): continue
    with tarfile.open(p + ".tmp", "w") as t:
        for m in sh: t.add(f"{R}/{m}.sng", arcname=f"{m}.sng")
    os.replace(p + ".tmp", p); print("wrote", p, os.path.getsize(p) // 2**20, "MB", flush=True)
print("ALLSHARDS")
