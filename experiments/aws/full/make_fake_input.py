"""Mini-test fixture: a fake cloud input built from local files. 40 old ok songs (6 of them val31) -> old_npz_0.tar + old_meta.tar;
60 OTHER old ok songs disguised as new songs -> shard_00_out.tar / shard_01_out.tar (+ fake stems, index_shard_XX.jsonl with fake non-ok records).
Deliberate traps: 3 'new' charts renamed to the key of an old val31 song (case/markup variants), 2 'new' charts with a groupId of a frozen val group,
2 'new' charts with the same key as each other, a duplicate md5 in two shards, an 'ok' record without an npz.
Usage: .venv/bin/python experiments/aws/full/make_fake_input.py OUTDIR"""
import sys, json, tarfile, io, time
from pathlib import Path
import numpy as np
from chartgen.dataset import split_records
P = Path("/Volumes/maxone/chartgen/processed"); out = Path(sys.argv[1]); (out / "old").mkdir(parents=True, exist_ok=True); (out / "new").mkdir(exist_ok=True)
recs = [json.loads(l) for l in open(P / "index.jsonl")]; ok = [r for r in recs if r["status"] == "ok"]
tr, va = split_records(ok); rng = np.random.default_rng(5)
fz = json.load(open("/Volumes/maxone/chartgen/val_frozen.json"))
old_val = [va[i] for i in rng.permutation(len(va))[:6]]; rest = [tr[i] for i in rng.permutation(len(tr))]
old = old_val + rest[:34]; new = [dict(r) for r in rest[34:94]]
# traps
for i, vr in enumerate(old_val[:3]):
    new[i]["artist"] = "  " + str(vr["artist"]).upper() + "  "; new[i]["name"] = "<color=#ff0000>" + str(vr["name"]) + "</color>!"
vg = [g for g in fz["groupId"] if g is not None and g not in {r.get("groupId") for r in old_val}][:2]
for i, g in enumerate(vg): new[3 + i]["groupId"] = g
new[6]["artist"], new[6]["name"] = "Same Band", "Same Song"; new[7]["artist"], new[7]["name"] = "same  band", "Same Song (!)"
def add(tf, name, data):
    ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = int(time.time()); tf.addfile(ti, io.BytesIO(data))
with tarfile.open(out / "old/old_npz_0.tar", "w") as tf:
    for r in old: tf.add(P / f"{r['md5']}.npz", arcname=f"processed/{r['md5']}.npz")
with tarfile.open(out / "old/old_meta.tar", "w") as tf:
    add(tf, "index_old.jsonl", "".join(json.dumps(r) + "\n" for r in old + [{"md5": "f" * 32, "status": "out_of_sync"}]).encode()); tf.add("/Volumes/maxone/chartgen/val_frozen.json", arcname="val_frozen.json")
for sh in range(2):
    mine = new[sh::2]; lines = [dict(r) for r in mine]
    lines += [{"md5": f"{sh}e" + "0" * 30, "status": "error", "error": "x"}, {"md5": f"{sh}d" + "0" * 30, "status": "no_expert_drums"}]
    if sh == 0: lines.append({**new[0], "md5": "a" * 32})                 # claims ok, npz missing
    with tarfile.open(out / f"new/shard_{sh:02d}_out.tar", "w") as tf:
        for r in mine:
            tf.add(P / f"{r['md5']}.npz", arcname=f"processed/{r['md5']}.npz"); add(tf, f"processed/stems/{r['md5']}.opus", b"fake")
        if sh == 1: tf.add(P / f"{new[0]['md5']}.npz", arcname=f"processed/{new[0]['md5']}.npz")      # same md5 also in shard_00 (listed there)
        add(tf, f"processed/index_shard_{sh:02d}.jsonl", "".join(json.dumps(r) + "\n" for r in lines).encode())
json.dump({"old": [r["md5"] for r in old], "new": [r["md5"] for r in new], "old_val": [r["md5"] for r in old_val]}, open(out / "fixture.json", "w"))
print("fixture:", len(old), "old,", len(new), "new,", len(old_val), "val31 among old")
