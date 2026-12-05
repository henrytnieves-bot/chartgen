"""Statistics of the built cache: hours/songs/hits per pad and per fine class by source x condition x split; + hits in the groups of interest."""
import json, sys, collections
sys.path.insert(0, "experiments/instr")
import numpy as np
from icache import ICache
PADS = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]
c = ICache(); out = {}
g = collections.defaultdict(lambda: dict(songs=0, frames=0, pad=collections.Counter(), fine=collections.Counter(), ign=0, seqs=set()))
for s in c.songs:
    k = f"{s['source']}/{s['cond']}/{s['split']}"; r = g[k]
    r["songs"] += 1; r["frames"] += s["len"]; r["ign"] += len(s["ign_times"]); r["seqs"].add(s["seq"])
    r["pad"].update(PADS[p] for p in s["expert_pads"]); r["fine"].update(s["fine"])
for k in sorted(g):
    r = g[k]; print(f"{k}: {r['songs']} songs, {len(r['seqs'])} seq/songs, {r['frames']/360000:.2f} h, hits {sum(r['pad'].values())}, ignored-regions {r['ign']}")
    print("   pads:", {p: r["pad"][p] for p in PADS}); print("   fine:", dict(sorted(r["fine"].items())))
    out[k] = dict(songs=r["songs"], seqs=len(r["seqs"]), hours=r["frames"] / 360000, pads={p: r["pad"][p] for p in PADS}, fine=dict(r["fine"]), ign=r["ign"])
tot = collections.defaultdict(collections.Counter)
for k, r in g.items():
    sp = k.split("/")[2]
    for p in PADS: tot[sp + "/" + k.split("/")[1]][p] += r["pad"][p]
print("\nhits by split/cond (all sources):")
for k in sorted(tot): print(k, dict(tot[k]))
# groups: crash family / ride / tom (unique performances only: sep and clean of the same item share hits, counts above count both)
fam = collections.defaultdict(collections.Counter)
for s in c.songs:
    for p, f in zip(s["expert_pads"], s["fine"]):
        gname = "crash_family(g_cym)" if p == 7 else "ride(b_cym)" if p == 5 else "tom(y)" if p == 2 else "tom(b/g)" if p in (4, 6) else None
        if gname: fam[f"{s['split']}/{s['cond']}"][gname] += 1
print("\ncrash/ride/tom hits by split/cond:")
for k in sorted(fam): print(k, dict(fam[k]))
out["groups"] = {k: dict(v) for k, v in fam.items()}
json.dump(out, open("/Volumes/maxone/chartgen/instruments/icache/stats.json", "w"), indent=1, default=int)
