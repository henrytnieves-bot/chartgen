"""Kick errors of fit variant D (2x) on the 20 fit songs vs references and kick2x (Expert+) notes. CPU."""
import sys, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "experiments/instr")
import numpy as np
from fit_common import SEL
from common import Corpus, decode_fast
from chartgen.events import match_count
from chartgen import config
sel = json.load(open(SEL)); c = Corpus()
name = sys.argv[1] if len(sys.argv) > 1 else "D"; dirp = sys.argv[2] if len(sys.argv) > 2 else "/Volumes/maxone/chartgen/aws/out/fit3b/fit"
r = json.load(open(f"{dirp}/{name}.result.json")); th = np.array(r["thresholds"], np.float32)
z = np.load(f"{dirp}/{name}.probs_final.npz")
tot = dict(ref=0, est=0, tp=0, added=0, added_near2x=0, n2x=0, n2x_hit=0, missed=0)
for i, d in enumerate(sel["chart"]):
    s = c.train[d["idx"]]; p = z[f"p{i}"].astype(np.float32)
    pz = np.load(f"{config.PROCESSED_DIR}/{s['md5']}.npz"); k2 = pz["kick2x"] + (float(s.get("sync_offset", 0)) if False else 0)
    ev = decode_fast(p, th); et = np.sort(ev.times[ev.pads == 0]); rt = np.sort(s["expert_times"][s["expert_pads"] == 0])
    # also check kick2x in the corpus song dict
    k2s = np.asarray(s.get("kick2x", k2)); 
    # unmatched estimates: nearest ref distance > 0.05
    def unmatched(a, b, tol=0.05):
        if len(b) == 0: return a
        j = np.searchsorted(b, a); dl = np.abs(a - b[np.clip(j - 1, 0, len(b) - 1)]); dr = np.abs(a - b[np.clip(j, 0, len(b) - 1)]); return a[np.minimum(dl, dr) > tol]
    add = unmatched(et, rt); mis = unmatched(rt, et)
    near = 0
    if len(k2s):
        near = int((np.abs(add[:, None] - k2s[None, :]).min(1) <= 0.05).sum()) if len(add) else 0
    hit = int((np.abs(k2s[:, None] - et[None, :]).min(1) <= 0.05).sum()) if len(k2s) and len(et) else 0
    # also nearest-ref gap stats for added: in-between spacing
    gap = np.abs(add[:, None] - rt[None, :]).min(1) if len(add) and len(rt) else np.array([])
    print(f"{i:2d} {d['name'][:28]:28s} ref {len(rt):5d} est {len(et):5d} added {len(add):4d} (near kick2x {near:4d}) missed {len(mis):3d} kick2x {len(k2s):4d} kick2x_predicted {hit:4d} | added gap-to-ref median {np.median(gap) if len(gap) else 0:.3f}s")
    tot["ref"] += len(rt); tot["est"] += len(et); tot["added"] += len(add); tot["added_near2x"] += near; tot["n2x"] += len(k2s); tot["n2x_hit"] += hit; tot["missed"] += len(mis)
print(tot)
