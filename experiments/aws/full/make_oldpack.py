"""Pack the locally processed OK songs for upload (runs locally, CPU/IO only, low memory: files are streamed).
Writes /Volumes/maxone/chartgen/aws/oldpack/{old_npz_0.tar, old_npz_1.tar, ..., old_meta.tar}
  old_npz_<k>.tar : members processed/<md5>.npz  (no stems), each tar < LIMIT bytes (default 4.4e9; 2 tars for the 8.3 GB set)
  old_meta.tar    : index_old.jsonl (the local processed/index.jsonl, ok + non-ok records, de-duplicated by md5) and val_frozen.json
Usage: .venv/bin/python experiments/aws/full/make_oldpack.py [--out DIR] [--limit BYTES] [--proc DIR] [--max N] [--frozen PATH]"""
import argparse, json, os, tarfile, time, io
from pathlib import Path
ap = argparse.ArgumentParser()
ap.add_argument("--proc", default="/Volumes/maxone/chartgen/processed"); ap.add_argument("--frozen", default="/Volumes/maxone/chartgen/val_frozen.json")
ap.add_argument("--out", default="/Volumes/maxone/chartgen/aws/oldpack"); ap.add_argument("--limit", type=float, default=4.4e9)
ap.add_argument("--max", type=int, default=0, help="debug: only the first N ok songs"); ap.add_argument("--names", default="", help="debug: file with md5s to include (one per line)")
a = ap.parse_args()
proc, out = Path(a.proc), Path(a.out); out.mkdir(parents=True, exist_ok=True)
recs, seen = [], set()
for l in open(proc / "index.jsonl"):
    r = json.loads(l)
    if r["md5"] in seen: continue
    seen.add(r["md5"]); recs.append(r)
ok = [r for r in recs if r["status"] == "ok" and (proc / f"{r['md5']}.npz").exists()]
print(f"{len(recs)} index records, {len(ok)} ok with an .npz", flush=True)
ok = sorted(ok, key=lambda r: r["md5"])
if a.names: keep = set(open(a.names).read().split()); ok = [r for r in ok if r["md5"] in keep]
if a.max: ok = ok[:a.max]
sizes = {r["md5"]: os.path.getsize(proc / f"{r['md5']}.npz") for r in ok}
groups, cur, cs = [], [], 0
for r in ok:
    s = sizes[r["md5"]] + 1024
    if cur and cs + s > a.limit: groups.append(cur); cur, cs = [], 0
    cur.append(r["md5"]); cs += s
if cur: groups.append(cur)
# balance two tars roughly when the set fits in 2 (greedy fill above would leave the 2nd small): re-split evenly by size
tot = sum(sizes.values())
if len(groups) > 1:
    k = len(groups); tgt = tot / k; groups, cur, cs = [], [], 0
    for r in ok:
        s = sizes[r["md5"]] + 1024
        if cur and cs + s > tgt * 1.0 and len(groups) < k - 1: groups.append(cur); cur, cs = [], 0
        cur.append(r["md5"]); cs += s
    groups.append(cur)
t0 = time.time(); report = {}
for gi, g in enumerate(groups):
    p = out / f"old_npz_{gi}.tar"; tmp = p.with_name(p.name + ".tmp")
    with tarfile.open(tmp, "w") as tf:
        for i, md5 in enumerate(g):
            tf.add(proc / f"{md5}.npz", arcname=f"processed/{md5}.npz")
            if i % 200 == 0: print(f"tar {gi} {i}/{len(g)} {time.time()-t0:.0f}s", flush=True)
    tmp.replace(p); report[p.name] = {"songs": len(g), "bytes": p.stat().st_size}; print(p.name, report[p.name], flush=True)
    assert p.stat().st_size < 4.5e9
p = out / "old_meta.tar"; tmp = p.with_name(p.name + ".tmp")
with tarfile.open(tmp, "w") as tf:
    data = ("".join(json.dumps(r) + "\n" for r in recs)).encode()
    ti = tarfile.TarInfo("index_old.jsonl"); ti.size = len(data); ti.mtime = int(time.time()); tf.addfile(ti, io.BytesIO(data))
    tf.add(a.frozen, arcname="val_frozen.json")
tmp.replace(p); report[p.name] = {"bytes": p.stat().st_size}
json.dump({"n_index_records": len(recs), "n_ok_packed": len(ok), "tars": report, "seconds": time.time() - t0}, open(out / "oldpack_report.json", "w"), indent=1)
print("DONE", json.dumps(report), f"{time.time()-t0:.0f}s", flush=True)
