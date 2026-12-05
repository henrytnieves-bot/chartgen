"""(1) near-miss refinement by p/threshold, (2) model F1 against each human chart of the pair vs human-human F1 (same songs, merged level). CPU only."""
import sys, pickle
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "src")
import numpy as np
from common import decode_fast
from chartgen.events import match_count, prf
from cons_build import LEVELS, CLASS_NAMES
OUT = "/Volumes/maxone/chartgen/capacity/cons/"
D = pickle.load(open(OUT + "eval.pkl", "rb")); res, TH = D["res"], D["TH"]; units = pickle.load(open(OUT + "units.pkl", "rb"))["units"]
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)
lv = "merged"; mp = LEVELS[lv]
for mn in "ABS":
    co = res[mn][lv]["cons"]; miss = ~co["found"]; th = TH[mn]; cnt = {}
    for c in range(6):
        pads = [p for p in range(8) if mp[p] == c]; sel = miss & (co["cls"] == c)
        pk = co["peak8"][sel][:, pads]; mx = pk.max(1); ratio = (pk / th[pads][None]).max(1)
        above = (pk >= th[pads][None]).any(1)
        near = (mx >= 0.2) & ~above
        cnt[CLASS_NAMES[lv][c]] = dict(missed=int(sel.sum()), near_total=int(near.sum()), near_ratio_ge_0p75=int((near & (ratio >= 0.75)).sum()), near_ratio_0p5_0p75=int((near & (ratio >= 0.5) & (ratio < 0.75)).sum()), near_ratio_lt_0p5=int((near & (ratio < 0.5)).sum()))
    tot = {k: sum(v[k] for v in cnt.values()) for k in next(iter(cnt.values()))}
    P(f"[{mn}] near-miss refinement (merged level, p/threshold of the best acceptable pad):", cnt, "TOTAL", tot)
P("\nModel F1 vs each human chart (50 ms, merged level lowtom+bgcym), pooled over the same 32 units; human-human pooled F1 on the same units")
P_ = {}
for mn in "ABS":
    P_[mn] = pickle.load(open(OUT + "probs_%s.npz" % mn, "rb")) if False else np.load(OUT + f"probs_{mn}.npz")
mpv = LEVELS["merged"]
def f1_counts(te, pe, tr, pr_):
    ce = np.array([mpv[int(x)] for x in pe]); cr = np.array([mpv[int(x)] for x in pr_]); tot = np.zeros(3, int)
    for k in range(6): tot += [match_count(te[ce == k], tr[cr == k]), int((ce == k).sum()), int((cr == k).sum())]
    return tot
hh = np.zeros(3, int); mm = {m: np.zeros(3, int) for m in "ABS"}
for ui, u in enumerate(units):
    hh += f1_counts(u["ta"], u["pa"], u["tb"], u["pb"]) + f1_counts(u["tb"], u["pb"], u["ta"], u["pa"])
    for mn in "ABS":
        ev = decode_fast(P_[mn][u["md5"]].astype(np.float32), TH[mn])
        mm[mn] += f1_counts(ev.times, ev.pads.astype(int), u["ta"], u["pa"]) + f1_counts(ev.times, ev.pads.astype(int), u["tb"], u["pb"])
P("human-human (both directions pooled) F1", round(prf(*map(int, hh))[2], 3), "P", round(prf(*map(int, hh))[0], 3), "R", round(prf(*map(int, hh))[1], 3))
for mn in "ABS": p, r, f = prf(*map(int, mm[mn])); P(f"model {mn} vs human charts: F1 {f:.3f} P {p:.3f} R {r:.3f}")
open(OUT + "extra.txt", "w").write("\n".join(lines))
