import sys; sys.path.insert(0, "experiments/post")
import numpy as np, pickle
from crash_lib import *
T = table("tune_small"); pickle.dump(T, open(OUT / "peaks_tune_small.pkl", "wb"))
def frac(m, key): return f"{T[key][m].sum():5d}/{m.sum():5d} = {T[key][m].mean():.3f}" if m.sum() else "n/a"
g = (T["col"] == PG) & ~T["above"] & (T["p"] >= .15)
m0 = g & ~T["dy"] & ~T["db"] & ~T["dg"]
print("no other model cymbal sub-thr g peaks", m0.sum())
print("-- by drum activity (max of kick/snare/tom prob within 3 frames) and p_g")
for a, b in ((0, .1), (.1, .3), (.3, .6), (.6, 1.01)):
    for pa, pb_ in ((.15, .25), (.25, .35), (.35, .45)):
        m = m0 & (T["pdrum"] >= a) & (T["pdrum"] < b) & (T["p"] >= pa) & (T["p"] < pb_)
        print(f"pdrum [{a},{b}) pg [{pa},{pb_}) n={m.sum():5d} green {frac(m,'hg')} b|g {frac(m,'hbg')} any {frac(m,'hany')}")
print("-- bare peaks (pdrum<.1) in a regular run: both neighbours 0.1-0.4 s")
reg = (T["gap_prev"] > .1) & (T["gap_prev"] < .4) & (T["gap_next"] > .1) & (T["gap_next"] < .4)
for nm, m in (("pdrum<.1 & regular", m0 & (T["pdrum"] < .1) & reg), ("pdrum<.1 & not regular", m0 & (T["pdrum"] < .1) & ~reg), ("pdrum>=.1 & regular", m0 & (T["pdrum"] >= .1) & reg)):
    for pa, pb_ in ((.15, .25), (.25, .35), (.35, .45)):
        mm = m & (T["p"] >= pa) & (T["p"] < pb_)
        print(f"{nm:26s} pg [{pa},{pb_}) n={mm.sum():5d} green {frac(mm,'hg')} b|g {frac(mm,'hbg')} any {frac(mm,'hany')}")
# per song distribution of regular+bare runs
print("songs with >=20 bare regular sub-thr g peaks:", len({int(s) for s in T['song'][m0 & (T['pdrum']<.1) & reg]}) )
