"""(5) in-sample effect, near-copy strata. CPU only."""
import sys, os, pickle
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
import numpy as np, torch
from common import Corpus, decode_fast
from chartgen.events import match_count
OUT = "/Volumes/maxone/chartgen/capacity/cons/"
units = pickle.load(open(OUT + "units.pkl", "rb"))["units"]; D = pickle.load(open(OUT + "eval.pkl", "rb")); res = D["res"]
f1 = np.array([u["f1_strict"] for u in units]); print("pair strict F1 quantiles", np.percentile(f1, [0, 25, 50, 75, 100]).round(3), "n>0.9:", int((f1 > 0.9).sum()), "n>0.85", int((f1 > 0.85).sum()))
for mn in "ABS":
    co = res[mn]["merged"]["cons"]; u_ = co["unit"]; found = co["found"]
    for nm, ok in (("all", np.ones(len(units), bool)), ("strictF1<=0.90", f1 <= 0.9), ("strictF1>0.90", f1 > 0.9)):
        m = ok[u_]; print(mn, nm, "units", int(ok.sum()), "n_cons", int(m.sum()), "recall", round(found[m].mean(), 4))
    # cymbal+tom only for <=0.9
    m = (f1 <= 0.9)[u_] & np.isin(co["cls"], [2, 3, 4, 5]); print(mn, "cym+tom, F1<=0.9: recall", round(found[m].mean(), 4), "n", int(m.sum()))
# in-sample vs held-out: model recall/precision vs corpus ref, merged
MP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 5}
c = Corpus(); by = {s["md5"]: s for s in c.songs}
def rec(ev, ref):
    tot = np.zeros(3, int); ce = np.array([MP[int(p)] for p in ev.pads]); cr = np.array([MP[int(p)] for p in ref.pads])
    for k in range(6): tot += [match_count(ev.times[ce == k], ref.times[cr == k]), int((ce == k).sum()), int((cr == k).sum())]
    return tot
thS = np.load("/Volumes/maxone/chartgen/experiments/big_run/train_thresholds.npy").astype(np.float32)
thA = np.asarray(torch.load("/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt", map_location="cpu", weights_only=False)["thresholds"], np.float32)
def f(t): tp, ne, nr = t; p, r = tp / ne, tp / nr; return dict(P=round(p, 3), R=round(r, 3), F1=round(2 * p * r / (p + r), 3))
md5s = sorted({u["md5"] for u in units})
for mn, th, vf in (("S", thS, "val_probs_sft_best.npz"), ("A", thA, "val_probs_v1_best.npz")):
    Z = np.load("/Volumes/maxone/chartgen/experiments/big_run/" + vf); Pm = np.load(OUT + f"probs_{mn}.npz")
    tin = sum(rec(decode_fast(Pm[m].astype(np.float32), th), c.ref(by[m])) for m in md5s)
    tv = sum(rec(decode_fast(Z[f"p{i}"].astype(np.float32), th), c.ref(s)) for i, s in enumerate(c.val))
    # all-train songs would be better but too big; sample 40 other train songs
    rng = np.random.default_rng(0); other = [s for s in c.train if s["md5"] not in set(md5s)]
    print(mn, "corpus-label agreement, merged: paired-songs (in-sample)", f(tin), "| val songs (held-out) n=%d" % len(c.val), f(tv))
