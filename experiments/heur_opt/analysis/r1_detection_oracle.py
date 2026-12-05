"""Oracle / headroom + threshold-sweep runner. usage: r1_detection_oracle.py <split> <out.json> [n]
Per song, runs base pipeline with modified hits (oracles use song.ref: ANALYSIS ONLY) and aggregates micro F1."""
import sys, os, json, hashlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, kit, base
from kit import BD, SD, TT, HH, CY
CLS = {0: BD, 1: SD, 2: TT, 3: HH, 4: TT, 5: CY, 6: TT, 7: CY}
THS = base.P["th"]
NAMES = "BD SD TT HH CY".split()

def match(est, ref, tol=0.05):
    """greedy; returns bool matched-est, bool matched-ref"""
    me, mr = np.zeros(len(est), bool), np.zeros(len(ref), bool)
    i = j = 0
    while i < len(est) and j < len(ref):
        d = est[i] - ref[j]
        if abs(d) <= tol: me[i] = mr[j] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return me, mr

def variants(hits, refc, kick2x):
    V = {"base": hits}
    for k in range(5):
        t, s = hits[k]; me, mr = match(t, refc[k])
        h = dict(hits); h[k] = (t[me], s[me]); V[f"fpfree_{NAMES[k]}"] = h
        rt = refc[k]; add = rt[~mr]
        h = dict(hits); tt = np.concatenate([t, add]); ss = np.concatenate([s, np.full(len(add), .5)]); o = np.argsort(tt)
        h[k] = (tt[o], ss[o]); V[f"fnfill_{NAMES[k]}"] = h
        h = dict(hits); h[k] = (rt.copy(), np.full(len(rt), .5)); V[f"perfect_{NAMES[k]}"] = h
    V["perfect_all"] = {k: (refc[k].copy(), np.full(len(refc[k]), .5)) for k in range(5)}
    V["fpfree_all"] = {k: (hits[k][0][match(hits[k][0], refc[k])[0]], hits[k][1][match(hits[k][0], refc[k])[0]]) for k in range(5)}
    # kick FPs that are kick2x strokes: remove detections near kick2x (that are unmatched)
    t, s = hits[BD]; me, _ = match(t, refc[BD])
    near2x = np.array([np.any(np.abs(kick2x - x) <= 0.05) for x in t]) if len(kick2x) else np.zeros(len(t), bool)
    keep = me | ~near2x
    h = dict(hits); h[BD] = (t[keep], s[keep]); V["drop_kick2x_fp"] = h
    # threshold sweeps handled outside (need re-detect)
    return V

def run(split, n):
    sl = kit.songs(split, n); acc = {}
    det = {k: [] for k in range(5)}
    for s in sl:
        song = s.blind(); ref = s.ref
        refc = {k: np.sort(ref.times[np.isin(ref.pads, [p for p, c in CLS.items() if c == k])]) for k in range(5)}
        hits = base.detect(song)
        V = variants(hits, refc, s.chart["kick2x"])
        for scale in (0.6, 0.8, 1.25, 1.6):
            for k in range(5):
                P2 = dict(base.P); th = list(THS); th[k] = THS[k] * scale; P2["th"] = th
                h = dict(hits); h[k] = base.detect(song, P2)[k]; V[f"th{scale}_{NAMES[k]}"] = h
        for name, h in V.items():
            ev = base.post(song, base.kick_snare(song, h) + base.toms(song, h) + base.cymbals(song, h))
            acc.setdefault(name, []).append(kit.song_stats(ev, ref))
        s.free()
    return {n_: kit.aggregate(v) for n_, v in acc.items()}

if __name__ == "__main__":
    split, out = sys.argv[1], sys.argv[2]; n = int(sys.argv[3]) if len(sys.argv) > 3 else None
    with kit.cpu_slots(1):
        res = run(split, n)
    json.dump({k: {"f1": v["f1"], "one_tom": v["one_tom_f1"], "lane": v["lane_f1"], "per_class": {c: v["per_class"][c]["f1"] for c in v["per_class"]}} for k, v in res.items()}, open(out, "w"), indent=1)
    b = res["base"]["f1"]
    for k, v in res.items(): print(f"{k:18s} f1 {v['f1']:.4f} ({v['f1']-b:+.4f}) one_tom {v['one_tom_f1']:.4f}")
