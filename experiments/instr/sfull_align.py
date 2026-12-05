"""Alignment check on a random (seed 0) 300 finished sfull items: isolated hits (no other chart hit within 100 ms) -> offset (frames) of the
spectral-flux peak within +-6 frames of the label, per column. Also fraction of items with zero hits (over the 300 and over all done).
  uv run python experiments/instr/sfull_align.py [N]  -> sfull/alignment.json"""
import json, sys
sys.path.insert(0, "experiments/instr")
import numpy as np
from sfull import SFull, COLS
from icache_align import flux, W

c = SFull(); N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
rng = np.random.default_rng(0)
ss = c.songs; pick = [ss[i] for i in sorted(rng.choice(len(ss), min(N, len(ss)), replace=False))]
per = {k: [] for k in range(8)}; zero = 0
for s in pick:
    t, p = s["expert_times"], s["expert_pads"]; zero += int(len(t) == 0)
    if not len(t):
        continue
    fl = flux(c.feats[s["start"]:s["start"] + s["len"]]); T = len(fl)
    o = np.argsort(t); t, p = t[o], p[o]
    for i, ti in enumerate(t):
        if (i > 0 and ti - t[i - 1] < 0.1) or (i + 1 < len(t) and t[i + 1] - ti < 0.1):
            continue
        cc = int(round(ti * 100))
        if cc - W < 0 or cc + W >= T:
            continue
        per[int(p[i])].append(int(np.argmax(fl[cc - W:cc + W + 1])) - W)
out = dict(n_items=len(pick), items_zero_hits=zero, all_done_items=len(ss), all_done_zero_hits=int(sum(len(s["expert_pads"]) == 0 for s in ss)), cols={})
allv = []
for k in range(8):
    v = np.array(per[k]); allv += per[k]
    out["cols"][COLS[k]] = dict(n=len(v), median=float(np.median(v)) if len(v) else None, within1=int((np.abs(v) <= 1).sum()), frac_within1=float((np.abs(v) <= 1).mean()) if len(v) else None,
                                exact0=int((v == 0).sum()), mean=float(v.mean()) if len(v) else None)
v = np.array(allv); out["all"] = dict(n=len(v), median=float(np.median(v)), within1=int((np.abs(v) <= 1).sum()), frac_within1=float((np.abs(v) <= 1).mean()))
json.dump(out, open("/Volumes/maxone/chartgen/instruments/sfull/alignment.json", "w"), indent=1); print(json.dumps(out, indent=1))
