"""Consensus / contested note sets for the usable human chart pairs, in the corpus time base. CPU only, no model."""
import sys, os, json, pickle, re, collections
sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from chartgen.events import match_count, TOL
CER = Path("/Volumes/maxone/chartgen/capacity/ceil"); OUT = Path("/Volumes/maxone/chartgen/capacity/cons"); OUT.mkdir(exist_ok=True, parents=True)
NAMES = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]
LEVELS = {  # pad -> class
    "strict8": {i: i for i in range(8)},
    "merged": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 5},   # low toms merged (4), blue/green cymbals merged (5)
    "family": {0: 0, 1: 1, 2: 2, 3: 3, 4: 2, 5: 3, 6: 2, 7: 3},    # kick / snare / any tom / any cymbal
}
CLASS_NAMES = {"strict8": NAMES, "merged": ["kick", "snare", "y_tom", "y_cym", "lowtom", "bg_cym"], "family": ["kick", "snare", "tom", "cym"]}

def greedy_pairs(a, b, tol=TOL):
    """indices (i, j) of the greedy one-to-one matching of two sorted lists (same rule as events.match_count)."""
    i = j = 0; out = []
    while i < len(a) and j < len(b):
        d = a[i] - b[j]
        if abs(d) <= tol: out.append((i, j)); i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return out

def best_offset(ta, tb, lo=-2.0, hi=2.0, step=0.005):
    best, bd = -1, 0
    for d in np.arange(lo, hi + 1e-9, step):
        n = match_count(ta + d, tb, 0.025)
        if n > best: best, bd = n, d
    for d in np.arange(bd - step, bd + step + 1e-9, 0.001):
        n = match_count(ta + d, tb, 0.025)
        if n > best: best, bd = n, d
    return float(bd), best

def sets(ta, pa, tb, pb, mp):
    """consensus / contested notes at one strictness level. consensus time = mean of the matched pair."""
    ca = np.array([mp[int(p)] for p in pa]); cb = np.array([mp[int(p)] for p in pb])
    cons_t, cons_c, cont_t, cont_c, cont_src = [], [], [], [], []
    for c in sorted(set(mp.values())):
        ia, ib = np.nonzero(ca == c)[0], np.nonzero(cb == c)[0]
        oa, ob = ia[np.argsort(ta[ia])], ib[np.argsort(tb[ib])]
        pr = greedy_pairs(ta[oa], tb[ob]); ma = {i for i, _ in pr}; mb = {j for _, j in pr}
        for i, j in pr: cons_t.append(0.5 * (ta[oa[i]] + tb[ob[j]])); cons_c.append(c)
        for k, i in enumerate(oa):
            if k not in ma: cont_t.append(ta[i]); cont_c.append(c); cont_src.append(0)
        for k, j in enumerate(ob):
            if k not in mb: cont_t.append(tb[j]); cont_c.append(c); cont_src.append(1)
    o = np.argsort(cons_t); q = np.argsort(cont_t)
    return dict(cons_t=np.array(cons_t)[o], cons_c=np.array(cons_c, int)[o], cont_t=np.array(cont_t)[q], cont_c=np.array(cont_c, int)[q], cont_src=np.array(cont_src, int)[q])

def norm(s):
    s = (s or "").lower(); s = re.sub(r"\(.*?\)|\[.*?\]", "", s); s = re.sub(r"\b(feat|ft)\b.*", "", s); s = s.replace("&", "and"); s = re.sub(r"\bthe\b", "", s)
    return re.sub(r"[^a-z0-9]", "", s)

if __name__ == "__main__":
    rows = pickle.load(open(CER / "scored.pkl", "rb")); ch = pickle.load(open(CER / "charts.pkl", "rb"))
    use = [r for r in rows if not r["gate"]]; nocopy = [r for r in use if r["exp:strict8"] <= 0.97]
    print("usable pairs", len(use), "near-copies (strict F1>0.97) dropped", len(use) - len(nocopy), "kept", len(nocopy))
    meta = pickle.load(open("/Volumes/maxone/chartgen/cache_big/songs.pkl", "rb")); S = {s["md5"]: s for s in meta["songs"]}; bias = meta["bias"]
    idx = {}
    for l in open("/Volumes/maxone/chartgen/processed/index.jsonl"):
        j = json.loads(l); idx[j["md5"]] = j
    by = collections.defaultdict(list)
    for s in S.values(): by[(norm(s["artist"]), norm(s["name"]))].append(s["md5"])
    units, excluded = [], []; verify = []
    for pi, r in enumerate(nocopy):
        A, B = ch[r["a"]], ch[r["b"]]; d = r["_d"]  # B ~ A + d
        song_key = (norm(r["artist"]), norm(r["name"]))
        ins = [m for m in (r["a"], r["b"]) if m in S]
        if ins:
            vals = [m for m in ins if S[m]["split"] == "val"]; M = (vals or ins)[0]; how = "own"
            sh = idx[M]["sync"]["offset"] - bias
            own = A if M == r["a"] else B
            n = match_count(np.sort(own["times"] + sh), np.sort(S[M]["expert_times"])); verify.append((M, n, len(own["times"]), len(S[M]["expert_times"])))
            if M == r["a"]: ta, tb = A["times"] + sh, B["times"] - d + sh
            else: tb, ta = B["times"] + sh, A["times"] + d + sh
        else:
            alt = [m for m in by.get(song_key, []) if m not in (r["a"], r["b"])]
            if not alt: excluded.append(dict(pair=pi, artist=r["artist"], name=r["name"], why="no features in cache")); continue
            best = None
            for m in alt:
                ref = np.sort(S[m]["expert_times"]); o, n = best_offset(np.unique(A["times"]), np.unique(ref))
                fr = n / min(len(np.unique(A["times"])), len(np.unique(ref)))
                if best is None or fr > best[2]: best = (m, o, fr)
            M, o, fr = best; how = f"alt(onset_agree={fr:.2f},off={o:.3f})"
            if fr < 0.8: excluded.append(dict(pair=pi, artist=r["artist"], name=r["name"], why=f"alt corpus chart disagrees ({fr:.2f})")); continue
            ta, tb = A["times"] + o, B["times"] - d + o
        u = dict(pair=pi, md5=M, a=r["a"], b=r["b"], artist=r["artist"], name=r["name"], song=song_key, split=S[M]["split"], how=how,
                 f1_strict=r["exp:strict8"], f1_merged=r["exp:lowtom+bgcym"], n_a=len(ta), n_b=len(tb), ta=ta, pa=A["pads"], tb=tb, pb=B["pads"])
        # consistency check: after mapping, A and B must match each other at 50 ms about as well as in the pair table
        u["agree_check"] = 2 * match_count(np.sort(ta), np.sort(tb)) / (len(ta) + len(tb))
        for lv, mp in LEVELS.items(): u[lv] = sets(ta, A["pads"], tb, B["pads"], mp)
        units.append(u)
    print("units", len(units), "excluded", len(excluded), "songs", len({u["song"] for u in units}))
    print("own-chart verification (matched, n_chart, n_ref) min match frac", min(v[1] / v[3] for v in verify), "n verified", len(verify))
    print("how", collections.Counter(u["how"].split("(")[0] for u in units), "split", collections.Counter(u["split"] for u in units))
    for lv in LEVELS:
        cn = [sum((u[lv]["cons_c"] == c).sum() for u in units) for c in range(len(CLASS_NAMES[lv]))]
        ct = [sum((u[lv]["cont_c"] == c).sum() for u in units) for c in range(len(CLASS_NAMES[lv]))]
        print(lv, "consensus", dict(zip(CLASS_NAMES[lv], map(int, cn))), "contested", dict(zip(CLASS_NAMES[lv], map(int, ct))))
    pickle.dump(dict(units=units, excluded=excluded, verify=verify, n_usable=len(use), n_nocopy=len(nocopy)), open(OUT / "units.pkl", "wb"))
