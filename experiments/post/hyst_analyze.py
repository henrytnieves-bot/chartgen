"""Step 1 report: precision of sub-threshold g_cym peaks vs human green / blue-or-green, by p, support form and what the model charted."""
import sys, pickle
sys.path.insert(0, "experiments/post")
import numpy as np
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
T, gaps = pickle.load(open(f"/Volumes/maxone/chartgen/post/hyst/table_{split}.pkl", "rb"))
g, bg = T["h_g"], T["h_bg"]
def row(name, m):
    n = int(m.sum())
    return f"{name:34s} n={n:6d}  green {g[m].sum():5d} ({g[m].mean() if n else 0:.3f})  b|g {bg[m].sum():5d} ({bg[m].mean() if n else 0:.3f})"
bins = [(0.15, 0.20), (0.20, 0.25), (0.25, 0.30), (0.30, 0.35), (0.35, 0.40), (0.40, 0.45)]
sup = {"all": np.ones(len(g), bool), "prox<=2s": T["dprox"] <= 2, "prox<=4s": T["dprox"] <= 4, "prox<=8s": T["dprox"] <= 8, "no crash within 8s": T["dprox"] > 8,
       "lattice": T["lat_k"] > 0, "lattice k=1": T["lat_k"] == 1, "lattice k>=2": T["lat_k"] >= 2, "kind&prox4": T["kind"] & (T["dprox"] <= 4), "kind": T["kind"]}
print("== precision by p bin and support (n, human green, human blue-or-green)", split)
for sn, sm in sup.items():
    print("--", sn)
    for lo, hi in bins: print("  ", row(f"p {lo:.2f}-{hi:.2f}", sm & (T["p"] >= lo) & (T["p"] < hi)))
print("== by what the model charted on the hit (p>=0.25)")
base = T["p"] >= 0.25
for nm, m in (("nothing (no y/b/snare/kick/tom)", T["c_none"]), ("hi-hat charted", T["c_y"]), ("ride charted", T["c_b"]), ("snare charted", T["c_sn"]), ("kick charted", T["c_k"]), ("tom charted", T["c_tom"]), ("green tom", T["c_gtom"])):
    print("  ", row(nm, base & m)); print("  ", row(nm + " & lattice", base & m & (T["lat_k"] > 0))); print("  ", row(nm + " & prox<=4", base & m & (T["dprox"] <= 4)))
print("== human on hit: hi-hat / ride share among candidates (p>=.25, lattice)")
m = base & (T["lat_k"] > 0); print("  human hi-hat", T["h_y"][m].mean().round(3), "human ride", T["h_b"][m].mean().round(3), "n", m.sum())
print("== human green gaps (s): pct", dict(zip((0.5, 1, 2, 5, 10), np.percentile(gaps, [0.5, 1, 2, 5, 10]).round(3))), "n", len(gaps))
for x in (0.1, 0.2, 0.3, 0.4, 0.5): print("   gaps <", x, ":", (gaps < x).sum(), f"({(gaps < x).mean():.4f})")
print("== run length (consecutive evenly spaced charted crashes carrying the lattice), p>=0.25")
for rl in (2, 3, 4, 5):
    m = base & (T["lat_k"] > 0) & (T["lat_run"] >= rl); print("  ", row(f"run>={rl}", m))
    for nm, c in (("nothing", T["c_none"]), ("hi-hat", T["c_y"]), ("ride", T["c_b"]), ("snare", T["c_sn"])):
        print("      ", row(f"run>={rl} & {nm}", m & c))
print("== distance to nearest charted crash (p>=0.25)")
dd = np.minimum(T["dprev"], T["dnext"])
for lo, hi in ((0, .15), (.15, .3), (.3, .45), (.45, .7), (.7, 1.0), (1.0, 2.0), (2.0, 4.0), (4, 99)):
    print("  ", row(f"d {lo}-{hi}", base & (dd >= lo) & (dd < hi)))
print("== p by hi-hat charted prob py bins (hi-hat charted, p>=.25)")
for lo, hi in ((0, .7), (.7, .8), (.8, .9), (.9, 1.01)):
    m = base & T["c_y"] & (T["py"] >= lo) & (T["py"] < hi); print("  ", row(f"py {lo}-{hi}", m))
