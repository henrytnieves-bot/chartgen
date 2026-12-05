"""Independent checks of cons study: (1) time-base mapping on 8 pairs + own consensus; (2) B recall per class; (3) buckets on 300 misses. CPU only."""
import sys, os, pickle, json
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
import numpy as np, torch
from common import Corpus, decode_fast
from chartgen.events import match_count, TOL
CER = "/Volumes/maxone/chartgen/capacity/ceil/"; OUT = "/Volumes/maxone/chartgen/capacity/cons/"
U = pickle.load(open(OUT + "units.pkl", "rb")); units = U["units"]
ch = pickle.load(open(CER + "charts.pkl", "rb")); rows = pickle.load(open(CER + "scored.pkl", "rb"))
c = Corpus(); by = {s["md5"]: s for s in c.songs}
meta = pickle.load(open("/Volumes/maxone/chartgen/cache_big/songs.pkl", "rb")); bias = meta["bias"]
idx = {}
for l in open("/Volumes/maxone/chartgen/processed/index.jsonl"):
    j = json.loads(l); idx[j["md5"]] = j
print("units", len(units), "splits", {s: sum(u["split"] == s for u in units) for s in ("train", "val")}, "songs", len({u["song"] for u in units}))
print("how", {h: sum(u["how"].startswith(h) for u in units) for h in ("own", "alt")})
# ---- (1) own-corpus mapping, independent: map chart through idx sync offset, compare to c.ref
own = [u for u in units if u["how"] == "own"]
rng = np.random.default_rng(1); pick = rng.choice(len(own), 8, replace=False)
for k in pick:
    u = own[k]; M = u["md5"]; s = by[M]
    # which chart is the corpus one?
    cm = u["a"] if u["a"] == M else u["b"]
    t = np.sort(ch[cm]["times"]) + (idx[M]["sync"]["offset"] - bias)
    ref = np.sort(s["expert_times"]); n = match_count(t, ref)
    # sanity: unshifted match (would be much worse if shift matters)
    n0 = match_count(np.sort(ch[cm]["times"]), ref)
    # does stored unit time of that chart equal this? 
    ut = np.sort(u["ta"] if cm == u["a"] else u["tb"])
    print(f"pair {u['pair']} {u['artist'][:15]}-{u['name'][:18]}: corpus chart notes {len(t)}, ref {len(ref)}, matched {n} ({n/len(ref):.4f}); no-shift matched {n0}; unit-times equal {np.allclose(ut, t)}")
# also: the other chart agreement
print("agree_check vs pair-table merged F1: max abs diff", max(abs(u["agree_check"] - u["f1_strict"]) for u in units), "(strict-level onset agreement vs strict F1)")
# independent consensus re-derivation (merged level) with a different matcher: Hungarian-free nearest-neighbor with used flags
MP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 5}
def cons_count(ta, pa, tb, pb, mp):
    out = np.zeros(6, int)
    for cl in range(6):
        a = np.sort(ta[[mp[int(p)] == cl for p in pa]]); b = np.sort(tb[[mp[int(p)] == cl for p in pb]])
        out[cl] = match_count(a, b)
    return out
tot = np.zeros(6, int); mism = 0
for u in units:
    mine = cons_count(u["ta"], u["pa"], u["tb"], u["pb"], MP); theirs = np.bincount(u["merged"]["cons_c"], minlength=6)
    tot += mine; mism += int((mine != theirs).any())
print("independent consensus merged per class", tot.tolist(), "total", int(tot.sum()), "units where count differs from theirs:", mism)
# ---- (2) recompute B per-class consensus recall (merged + strict), any-hit and one-to-one
thB = np.asarray(torch.load("/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt", map_location="cpu", weights_only=False)["thresholds"], np.float32)
P = np.load(OUT + "probs_B.npz"); print("B thresholds", thB.round(2).tolist())
def near(st, q):
    if len(st) == 0: return np.zeros(len(q), bool)
    i = np.searchsorted(st, q); lo = st[np.clip(i - 1, 0, len(st) - 1)]; hi = st[np.clip(i, 0, len(st) - 1)]
    return (np.abs(q - lo) <= TOL) | (np.abs(q - hi) <= TOL)
for lvname, mp in (("merged", MP), ("strict", {i: i for i in range(8)})):
    ncl = len(set(mp.values())); hit = np.zeros(ncl, int); hit1 = np.zeros(ncl, int); n = np.zeros(ncl, int)
    for u in units:
        ev = decode_fast(P[u["md5"]].astype(np.float32), thB); ec = np.array([mp[int(p)] for p in ev.pads]); s = u["merged" if lvname == "merged" else "strict8"]
        for cl in range(ncl):
            q = s["cons_t"][s["cons_c"] == cl]; m = np.sort(ev.times[ec == cl]); hit[cl] += near(m, q).sum(); n[cl] += len(q)
            hit1[cl] += match_count(m, np.sort(q))
    print(f"B {lvname} consensus recall (any-hit): ", (hit / n).round(3).tolist(), "ALL", round(hit.sum() / n.sum(), 4), "| one-to-one:", (hit1 / n).round(3).tolist(), "ALL", round(hit1.sum() / n.sum(), 4), "n", n.tolist())
# ---- (3) buckets for a 300-miss sample (own recompute from probs, peak window +-3 and +-5), model A, cymbals + toms (merged)
thA = np.asarray(torch.load("/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt", map_location="cpu", weights_only=False)["thresholds"], np.float32)
PA = np.load(OUT + "probs_A.npz"); recs = []
for ui, u in enumerate(units):
    pr = PA[u["md5"]].astype(np.float32); ev = decode_fast(pr, thA); ec = np.array([MP[int(p)] for p in ev.pads]); s = u["merged"]; T = len(pr)
    for cl in (2, 3, 4, 5):
        q = s["cons_t"][s["cons_c"] == cl]; found = near(np.sort(ev.times[ec == cl]), q); pads = [p for p in range(8) if MP[p] == cl]
        for t in q[~found]:
            f = int(round(t * 100)); r = {}
            for w in (3, 5):
                a, b = max(0, f - w), min(T, f + w + 1); r[w] = pr[a:b][:, pads].max(0)
            recs.append((ui, cl, t, r[3].max(), r[5].max(), bool((r[3] >= thA[pads]).any())))
print("A missed cymbal+tom consensus (merged):", len(recs))
sel = rng.choice(len(recs), 300, replace=False); S = [recs[i] for i in sel]
def bucket(p, above):
    return "above-th(conflict)" if above else ("nosig" if p < .05 else "weak" if p < .2 else "near")
from collections import Counter
for nm, k in (("w3", 3), ("w5", 4)):
    print("sample300", nm, dict(Counter(bucket(r[k], r[5] if nm == "w3" else False) for r in S)))
allc = Counter(bucket(r[3], r[5]) for r in recs); print("all misses cym+tom w3", dict(allc), "frac", {k: round(v / len(recs), 3) for k, v in allc.items()})
allc5 = Counter(bucket(r[4], False) for r in recs); print("all misses w5 (no conflict split)", dict(allc5))
# tom/bg split
for cl in (2, 3, 4, 5):
    R = [r for r in recs if r[1] == cl]; print("cls", cl, len(R), dict(Counter(bucket(r[3], r[5]) for r in R)))
