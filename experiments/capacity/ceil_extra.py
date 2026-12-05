import pickle, json, collections, numpy as np
from pathlib import Path
OUT = Path("/Volumes/maxone/chartgen/capacity/ceil")
rows = pickle.load(open(OUT / "scored.pkl", "rb")); use = [r for r in rows if not r["gate"]]
songs = collections.defaultdict(list)
for r in use: songs[(r["artist"].lower(), r["name"].lower())].append(r)
chs = collections.Counter(); 
for r in use: chs[r["a"]] += 1; chs[r["b"]] += 1
print("pairs", len(use), "unique songs", len(songs), "unique charts", len(chs), "charts in >1 pair", sum(v > 1 for v in chs.values()))
print("charter-pair top", collections.Counter(tuple(sorted((r["charter_a"], r["charter_b"]))) for r in use).most_common(6))
print("tiers", collections.Counter(r["tier"] for r in use), "how", collections.Counter(r["how"] for r in use))
copies = [r for r in use if r["exp:strict8"] > 0.97]; print("copies", len(copies))
rng = np.random.default_rng(0)
keys = list(songs)
for var in ["strict8", "lowtom+bgcym", "lane5", "lanefree"]:
    for nm, sel in (("all", lambda r: True), ("nocopy", lambda r: r["exp:strict8"] <= 0.97)):
        sm = np.array([np.mean([r[f"exp:{var}"] for r in songs[k] if sel(r)]) for k in keys if any(sel(r) for r in songs[k])])
        bs = [rng.choice(sm, len(sm)).mean() for _ in range(2000)]
        print(var, nm, "song-mean", round(sm.mean(), 3), "median", round(float(np.median(sm)), 3), "boot95", np.round(np.percentile(bs, [2.5, 97.5]), 3), "n_songs", len(sm), "q1/q3", np.round(np.percentile(sm, [25, 75]), 3))
# kick2x mismatch effect
import itertools
mm = [r for r in use if (r["k2_a"] > 0) != (r["k2_b"] > 0)]
print("k2 mismatch pairs", len(mm), "strict w/o k2", round(np.mean([r["exp:strict8"] for r in mm]), 3), "with", round(np.mean([r["k2:strict8"] for r in mm]), 3))
eq = [r for r in use if (r["k2_a"] > 0) == (r["k2_b"] > 0)]
print("k2 same status", len(eq), round(np.mean([r["exp:strict8"] for r in eq]), 3), round(np.mean([r["k2:strict8"] for r in eq]), 3))
# dyn mismatch
gh = lambda r, s: (r["dyn_a"] if s == "a" else r["dyn_b"])
dm = [r for r in use if (sum(r["dyn_a"]) > 0) != (sum(r["dyn_b"]) > 0)]; ds = [r for r in use if (sum(r["dyn_a"]) > 0) == (sum(r["dyn_b"]) > 0)]
print("dyn mismatch", len(dm), round(np.mean([r["exp:strict8"] for r in dm]), 3), "snareF1 pooled via counts")
def sn(rs):
    t = np.zeros(3, int)
    for r in rs: t += np.array(r["perclass_strict"]["snare"])
    return round(2 * t[0] / (t[1] + t[2]), 3), t.tolist()
print("snare agreement dyn-mismatch", sn(dm), "dyn-same", sn(ds), "none-with-dyn", sn([r for r in use if sum(r["dyn_a"]) + sum(r["dyn_b"]) == 0]))
# by format pairing
print("fmt", {k: (len(v), round(np.mean([r["exp:strict8"] for r in v]), 3)) for k, v in {f: [r for r in use if tuple(sorted((r["fmt_a"], r["fmt_b"]))) == f] for f in set(tuple(sorted((r["fmt_a"], r["fmt_b"]))) for r in use)}.items()})
# hi-hat density: y_cym counts A vs B ratio
t = np.zeros(3, int); ratios = []
for r in use:
    x = r["perclass_strict"]["y_cym"]; ratios.append(max(x[1], x[2]) / max(1, min(x[1], x[2])))
print("y_cym count ratio median", round(float(np.median(ratios)), 3), "pairs with >1.25x", sum(v > 1.25 for v in ratios))
# dropped pairs by gate: how many songs
allp = [r for r in rows if r["gate"]]; print("dropped", collections.Counter(r["gate"] for r in allp))
