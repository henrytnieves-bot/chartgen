"""Compact RAM-sized training subset (random-crop reads from the 10 GB memmap on the external disk were far too slow
with other jobs hammering the same disk): one random 3,000-frame (30 s) window per train song, same windows for every
variant. Saves feats/mask and y2 for original + rules A/B/C to /Volumes/maxone/chartgen/instruments/relabel/sub_*.npy"""
import sys; sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from common import Corpus
import relabel_rules as rr
W = 3000
c = Corpus(); rng = np.random.default_rng(0)
ys = {k: np.load(rr.OUT / f"y2_{k}.npy", mmap_mode="r") for k in "ABC"}
n = sum(min(W, s["len"]) for s in c.train)
F = np.zeros((n, 84), np.float16); M = np.zeros((n, 8), np.uint8); Y = {k: np.zeros((n, 8), np.uint8) for k in "OABC"}
offs = []; o = 0
for s in c.train:
    L = min(W, s["len"]); a = int(rng.integers(0, s["len"] - L + 1)); g = s["start"] + a
    F[o:o+L] = c.feats[g:g+L]; M[o:o+L] = c.mask[g:g+L]; Y["O"][o:o+L] = c.y2[g:g+L]
    for k in "ABC": Y[k][o:o+L] = ys[k][g:g+L]
    offs.append((o, L)); o += L
np.save(rr.OUT / "sub_feats.npy", F); np.save(rr.OUT / "sub_mask.npy", M); np.save(rr.OUT / "sub_offs.npy", np.array(offs))
for k in "OABC": np.save(rr.OUT / f"sub_y2_{k}.npy", Y[k])
print(n, "frames", n/100/3600, "h", {k: int((Y[k] != Y["O"]).any(1).sum()) for k in "ABC"}, "frames differing from original")
