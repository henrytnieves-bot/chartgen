"""Step 2: verify same recording, align charts, score A vs B (both directions) under our metric variants."""
import sys, json, pickle, collections
from pathlib import Path
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/src")
from chartgen.events import match_count, prf, TOL

OUT = Path("/Volumes/maxone/chartgen/capacity/ceil")
cands = json.load(open(OUT / "cands.json")); charts = pickle.load(open(OUT / "charts.pkl", "rb"))
# pad ids: 0 kick,1 snare,2 y_tom,3 y_cym,4 b_tom,5 b_cym,6 g_tom,7 g_cym
MAPS = {  # pad -> class id; None = dropped
    "strict8": {i: i for i in range(8)},
    "lowtom_merged": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 7},
    "lowtom+bgcym": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 4, 7: 5},
    "lowtom+allcym": {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 3, 6: 4, 7: 3},
    "lane5": {0: 0, 1: 1, 2: 2, 3: 2, 4: 3, 5: 3, 6: 4, 7: 4},
    "lanefree": {0: 0, 1: 1, 2: 2, 3: 3, 4: 2, 5: 3, 6: 2, 7: 3},
}
NAMES = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]

def counts(ta, pa, tb, pb, mp, tol=TOL):
    ca = np.array([mp[int(p)] for p in pa]); cb = np.array([mp[int(p)] for p in pb])
    out = {}
    for c in sorted(set(mp.values())):
        out[c] = (match_count(ta[ca == c], tb[cb == c], tol), int((ca == c).sum()), int((cb == c).sum()))
    return out
def f1_of(cnt):
    tp = sum(v[0] for v in cnt.values()); ne = sum(v[1] for v in cnt.values()); nr = sum(v[2] for v in cnt.values())
    return prf(tp, ne, nr)[2]

def best_offset(ta, tb, lo=-2.0, hi=2.0, step=0.005):
    """offset d s.t. tb ~ ta + d maximising matched onsets (tol 25 ms)."""
    best, bd = -1, 0
    for d in np.arange(lo, hi + 1e-9, step):
        n = match_count(ta + d, tb, 0.025)
        if n > best: best, bd = n, d
    # refine
    for d in np.arange(bd - step, bd + step + 1e-9, 0.001):
        n = match_count(ta + d, tb, 0.025)
        if n > best: best, bd = n, d
    return float(bd), best

def seg_offsets(ta, tb, d0, nseg=4):
    """per-segment (by time) offset near d0 -> drift"""
    edges = np.linspace(ta.min(), ta.max() + 1e-6, nseg + 1); res = []
    for i in range(nseg):
        a = ta[(ta >= edges[i]) & (ta < edges[i + 1])]
        b = tb[(tb >= edges[i] + d0 - 0.2) & (tb < edges[i + 1] + d0 + 0.2)]
        if len(a) < 30 or len(b) < 30: continue
        d, n = best_offset(a, b, d0 - 0.15, d0 + 0.15, 0.005)
        res.append((d, n / max(1, min(len(a), len(b)))))
    return res

def env_sim(ma, mb, max_lag=3.0):
    """max normalised xcorr of onset envelopes (100 fps) within +-max_lag s; returns (peak, lag_s)"""
    pa, pb = OUT / "env" / f"{ma}.npy", OUT / "env" / f"{mb}.npy"
    if not (pa.exists() and pb.exists()): return None, None
    a, b = np.load(pa), np.load(pb); a = a - a.mean(); b = b - b.mean()
    n = 1 << int(np.ceil(np.log2(len(a) + len(b))))
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)  # lag k: a[t+k] ~ b[t]
    L = int(max_lag * 100); idx = np.r_[0:L + 1, n - L:n]; vals = cc[idx]; k = np.argmax(vals)
    lag = idx[k] if idx[k] <= L else idx[k] - n
    return float(vals[k] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)), float(lag / 100)

rows = []
for p in cands["pairs"]:
    if not (p["indep"] and p["dl"] and p["drums"]): continue
    A, B = charts.get(p["a"]), charts.get(p["b"])
    r = dict(a=p["a"], b=p["b"], artist=p["artist"], name=p["name"], charter_a=p["charter_a"], charter_b=p["charter_b"], how=p["how"])
    if not (A and B and A["ok"] and B["ok"]):
        r["drop"] = "no_expert_drums_or_parse_error"; rows.append(r); continue
    r["n_a"], r["n_b"] = len(A["times"]), len(B["times"])
    r["len_a"], r["len_b"] = p["len_a"], p["len_b"]
    r["dur_diff_s"] = abs((p["len_a"] or 0) - (p["len_b"] or 0)) / 1000 if p["len_a"] and p["len_b"] else None
    if "audio_sec" in A and "audio_sec" in B: r["audio_dur_diff_s"] = abs(A["audio_sec"] - B["audio_sec"])
    r["env_corr"], r["env_lag_s"] = env_sim(p["a"], p["b"])
    ta, tb = A["times"], B["times"]
    d, n = best_offset(np.unique(ta), np.unique(tb))
    r["chart_offset_s"] = d; r["onset_agree"] = n / min(len(np.unique(ta)), len(np.unique(tb)))
    segs = seg_offsets(np.unique(ta), np.unique(tb), d)
    r["seg_offsets"] = [round(s[0], 3) for s in segs]; r["drift_s"] = (max(s[0] for s in segs) - min(s[0] for s in segs)) if len(segs) >= 2 else None
    r["fmt_a"], r["fmt_b"] = A["fmt"], B["fmt"]
    r["dyn_a"], r["dyn_b"] = (A["ghost"], A["accent"]), (B["ghost"], B["accent"])
    r["k2_a"], r["k2_b"] = len(A["kick2x"]), len(B["kick2x"])
    r["pro_a"], r["pro_b"] = A["ini"].get("pro_drums"), B["ini"].get("pro_drums")
    r["_d"] = d
    rows.append(r)

# ---- gate
def gate(r):
    """returns reason string if dropped; sets r['tier'] = 'strict' (dur<=1s) or 'extended' (dur<=5s but audio demonstrably matches)"""
    if "drop" in r: return r["drop"]
    if r.get("env_corr") is not None and r["env_corr"] < 0.15: return "audio_env_corr<0.15"
    if r["onset_agree"] < 0.30: return "chart_onset_agreement<0.30"
    if r["drift_s"] is not None and r["drift_s"] > 0.03: return "tempo_drift>30ms"
    d = r["dur_diff_s"]
    if d is not None and d > 1.0:
        if d <= 5.0 and r.get("env_corr") is not None and r["env_corr"] >= 0.7 and r["onset_agree"] >= 0.8: r["tier"] = "extended"; return None
        return "duration_diff>1s(not rescued)"
    r["tier"] = "strict"; return None
for r in rows: r["gate"] = gate(r)
print(collections.Counter(r["gate"] for r in rows))
json.dump([{k: v for k, v in r.items()} for r in rows], open(OUT / "pair_table.json", "w"), default=float)

# ---- scoring of usable pairs
res = []
for r in rows:
    if r["gate"]: continue
    A, B = charts[r["a"]], charts[r["b"]]
    for kk in ("exp", "k2"):
        ta, pa = A["times"] + r["_d"], A["pads"]; tb, pb = B["times"], B["pads"]
        if kk == "k2":
            ta = np.r_[ta, A["kick2x"] + r["_d"]]; pa = np.r_[pa, np.zeros(len(A["kick2x"]), int)]
            tb = np.r_[tb, B["kick2x"]]; pb = np.r_[pb, np.zeros(len(B["kick2x"]), int)]
        for v, mp in MAPS.items():
            cab = counts(ta, pa, tb, pb, mp); cba = counts(tb, pb, ta, pa, mp)
            r[f"{kk}:{v}"] = 0.5 * (f1_of(cab) + f1_of(cba))
            r[f"{kk}:{v}:cnt"] = {int(c): list(map(int, x)) for c, x in cab.items()}  # est=A, ref=B
        if kk == "exp":
            cab = counts(ta, pa, tb, pb, MAPS["strict8"])
            r["perclass_strict"] = {NAMES[c]: list(map(int, x)) for c, x in cab.items()}
    # disagreement categories (any-time match at 50 ms; class-agnostic onset first)
    ta, pa, tb, pb = A["times"] + r["_d"], A["pads"], B["times"], B["pads"]
    r["dis"] = None
    res.append(r)
pickle.dump(rows, open(OUT / "scored.pkl", "wb"))
print("usable", len(res))
