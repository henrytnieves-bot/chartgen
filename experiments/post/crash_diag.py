"""Diagnosis on tune_small (B probs, human charts)."""
import sys; sys.path.insert(0, "experiments/post")
import numpy as np, pickle, json
from crash_lib import *
T = table("tune_small"); pickle.dump(T, open(OUT / "peaks_tune_small.pkl", "wb"))
n_songs = len(T["md5"])
print("songs", n_songs, "peaks", len(T["p"]))
def frac(m, key): 
    return f"{T[key][m].sum()}/{m.sum()} = {T[key][m].mean():.3f}" if m.sum() else "n/a"
g = T["col"] == PG
sub = g & ~T["above"]
print("\n== sub-threshold g_cym peaks (p_g in [.15,.45)) human cymbal within 50 ms, by p_g bin")
edges = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45]
for a, b in zip(edges[:-1], edges[1:]):
    m = sub & (T["p"] >= a) & (T["p"] < b)
    print(f"p_g [{a:.2f},{b:.2f}) n={m.sum():6d}  green {frac(m,'hg'):>20}  blue {frac(m,'hb'):>20}  yellow {frac(m,'hy'):>20}  b|g {frac(m,'hbg'):>20}  any {frac(m,'hany'):>20}")
print("\n== same, p_g in [.15,.45), split by whether the model charts another cymbal (y/b/g) within 3 frames")
base = sub & (T["p"] >= .15)
for nm, m in (("no other model cymbal", base & ~T["dy"] & ~T["db"] & ~T["dg"]), ("hi-hat charted", base & T["dy"]), ("ride charted", base & T["db"]), ("any other charted", base & (T["dy"] | T["db"] | T["dg"]))):
    print(f"{nm:24s} n={m.sum():6d}  green {frac(m,'hg'):>20}  b|g {frac(m,'hbg'):>20}  any {frac(m,'hany'):>20}  snare-also {frac(m,'hsn')}")
print("\n== no other model cymbal, by p_any (1-(1-pb)(1-pg)) bin   (pbw/pgw: max within 3 frames)")
m0 = base & ~T["dy"] & ~T["db"] & ~T["dg"]
pany = 1 - (1 - T["pbw"]) * (1 - T["pgw"])
for a, b in ((0.15, .25), (.25, .35), (.35, .45), (.45, .55), (.55, .7), (.7, 1.01)):
    m = m0 & (pany >= a) & (pany < b)
    print(f"p_any [{a:.2f},{b:.2f}) n={m.sum():6d} green {frac(m,'hg'):>20} b|g {frac(m,'hbg'):>20} any {frac(m,'hany'):>20}")
print("\n== no other model cymbal, p_g in [.25,.45): by p_b (ride evidence)")
for a, b in ((0, .05), (.05, .15), (.15, .3), (.3, .7)):
    m = m0 & (T["p"] >= .25) & (T["pbw"] >= a) & (T["pbw"] < b)
    print(f"p_b [{a:.2f},{b:.2f}) n={m.sum():6d} green {frac(m,'hg'):>20} blue {frac(m,'hb'):>20} b|g {frac(m,'hbg'):>20}")
print("\n== context: no other model cymbal, p_g in [.20,.45): by # sub-threshold g peaks within +-2 s and # charted y/b time-keeping notes within +-2 s")
mm = m0 & (T["p"] >= .2)
for a, b in ((0, 2), (2, 5), (5, 10), (10, 99)):
    for ca, cb in ((0, 1), (1, 8), (8, 999)):
        m = mm & (T["ctx_sub_g"] >= a) & (T["ctx_sub_g"] < b) & (T["ctx_tk"] >= ca) & (T["ctx_tk"] < cb)
        if m.sum() >= 20: print(f"sub_g [{a},{b}) tk [{ca},{cb}) n={m.sum():6d} green {frac(m,'hg'):>20} b|g {frac(m,'hbg'):>20} any {frac(m,'hany'):>20}")
print("\n== sub-threshold b_cym peaks (p_b in [.15,.70))")
bb = (T["col"] == PB) & ~T["above"]
for a, b in zip([0.1,0.15,0.2,0.3,0.4,0.5,0.6],[0.15,0.2,0.3,0.4,0.5,0.6,0.7]):
    m = bb & (T["p"] >= a) & (T["p"] < b)
    print(f"p_b [{a:.2f},{b:.2f}) n={m.sum():6d}  blue {frac(m,'hb'):>20} green {frac(m,'hg'):>20} yellow {frac(m,'hy'):>20} b|g {frac(m,'hbg'):>20} any {frac(m,'hany'):>20}")
bb2 = bb & (T["p"] >= .3)
for nm, m in (("no other model cymbal", bb2 & ~T["dy"] & ~T["db"] & ~T["dg"]), ("hi-hat charted", bb2 & T["dy"]), ("crash charted", bb2 & T["dg"])):
    print(f"p_b>=.3 {nm:24s} n={m.sum():6d} blue {frac(m,'hb'):>20} b|g {frac(m,'hbg'):>20} any {frac(m,'hany'):>20}")
print("\n== sub-threshold y_cym peaks (p_y in [.3,.65)) hits")
yy = (T["col"] == PY) & ~T["above"]
for a, b in ((.15,.3),(.3,.45),(.45,.55),(.55,.65)):
    m = yy & (T["p"] >= a) & (T["p"] < b)
    print(f"p_y [{a:.2f},{b:.2f}) n={m.sum():6d} yellow {frac(m,'hy'):>20} b|g {frac(m,'hbg'):>20} any {frac(m,'hany'):>20}")
print("\n== above-threshold reference: g peaks >=.45 and b peaks >= .7")
m = (T["col"] == PG) & T["above"]; print("g>=.45 n", m.sum(), "green", frac(m, "hg"), "b|g", frac(m, "hbg"), "any", frac(m, "hany"))
m = (T["col"] == PB) & T["above"]; print("b>=.70 n", m.sum(), "blue", frac(m, "hb"), "b|g", frac(m, "hbg"), "any", frac(m, "hany"))
