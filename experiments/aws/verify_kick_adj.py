"""Overall + kick F1 on fit songs with estimated kicks that are unmatched but within 50 ms of a kick2x (Expert+) note removed. CPU."""
import sys, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "experiments/instr")
import numpy as np
from fit_common import SEL
from common import Corpus, decode_fast
from chartgen.events import match_count, prf
from chartgen import config
sel = json.load(open(SEL)); c = Corpus()
for name, dirp in [("A","fit3"),("B","fit3"),("C","fit3"),("D","fit3b")]:
    dp=f"/Volumes/maxone/chartgen/aws/out/{dirp}/fit"; r = json.load(open(f"{dp}/{name}.result.json")); th = np.array(r["thresholds"], np.float32); z = np.load(f"{dp}/{name}.probs_final.npz")
    cc = np.zeros((8,3), int); cc2 = np.zeros((8,3), int)
    for i, d in enumerate(sel["chart"]):
        s = c.train[d["idx"]]; ev = decode_fast(z[f"p{i}"].astype(np.float32), th); k2 = np.asarray(s["kick2x"])
        for cl in range(8):
            e = np.sort(ev.times[ev.pads == cl]); rt = np.sort(s["expert_times"][s["expert_pads"] == cl])
            tp = match_count(e, rt); cc[cl] += [tp, len(e), len(rt)]
            if cl == 0 and len(k2):
                if len(rt): j = np.searchsorted(rt, e); dd = np.minimum(np.abs(e - rt[np.clip(j-1,0,len(rt)-1)]), np.abs(e - rt[np.clip(j,0,len(rt)-1)]))
                else: dd = np.full(len(e), 9.)
                near = np.abs(e[:, None] - k2[None, :]).min(1) <= 0.05 if len(e) else np.zeros(0, bool)
                e2 = e[~((dd > 0.05) & near)]
            else: e2 = e
            cc2[cl] += [match_count(e2, rt), len(e2), len(rt)]
    f = lambda m: prf(*m.sum(0))[2]
    print(name, "F1", round(f(cc),4), "kickF1", round(prf(*cc[0])[2],4), "-> adjusted F1", round(f(cc2),4), "kickF1", round(prf(*cc2[0])[2],4), "(n_est kick", cc[0][1], "->", cc2[0][1], ")")
