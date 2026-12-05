"""Model (sft_big val probs, train-tuned thresholds) scored under the SAME variants as the human pairs. CPU only."""
import sys, json, pickle
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from common import Corpus, decode_fast
sys.path.insert(0, "experiments/capacity")
from chartgen.events import match_count, prf
OUT = Path("/Volumes/maxone/chartgen/capacity/ceil")
MAPS = {"strict8": {i: i for i in range(8)}, "lowtom_merged": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 7},
        "lowtom+bgcym": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 5}, "lowtom+allcym": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 3, 6: 4, 7: 3},
        "lane5": {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4}, "lanefree": {0: 0, 1: 1, 2: 2, 3: 3, 4: 2, 5: 3, 6: 2, 7: 3}}
c = Corpus()
z = np.load("/Volumes/maxone/chartgen/experiments/big_run/val_probs_sft_best.npz")
th = np.load("/Volumes/maxone/chartgen/experiments/big_run/train_thresholds.npy")
print("thresholds (train-tuned)", th)
preds = [(z[f"p{i}"].astype(np.float32), c.ref(s)) for i, s in enumerate(c.val)]
res = {}
persong = {v: [] for v in MAPS}; tot = {v: {} for v in MAPS}
for p, ref in preds:
    ev = decode_fast(p, th)
    for v, mp in MAPS.items():
        ce = np.array([mp[int(x)] for x in ev.pads]); cr = np.array([mp[int(x)] for x in ref.pads]); tp = ne = nr = 0
        for k in sorted(set(mp.values())):
            a, b, d = match_count(ev.times[ce == k], ref.times[cr == k]), int((ce == k).sum()), int((cr == k).sum())
            tp += a; ne += b; nr += d; t = tot[v].setdefault(k, np.zeros(3, int)); t += [a, b, d]
        persong[v].append(prf(tp, ne, nr)[2])
out = {}
for v in MAPS:
    T = sum(tot[v].values()); ps = np.array(persong[v])
    out[v] = dict(pooled=round(prf(*map(int, T))[2], 3), per_song_mean=round(float(ps.mean()), 3), per_song_median=round(float(np.median(ps)), 3),
                  q1=round(float(np.percentile(ps, 25)), 3), q3=round(float(np.percentile(ps, 75)), 3), per_class={k: round(prf(*map(int, t))[2], 3) for k, t in tot[v].items()}, n_songs=len(ps))
print(json.dumps(out, indent=1)); json.dump(out, open(OUT / "model_val.json", "w"), indent=1)
