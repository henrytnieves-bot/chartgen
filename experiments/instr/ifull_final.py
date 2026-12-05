"""Final paired bootstrap (1000 resamples, same track indices for all runs, seeds averaged per track)."""
import json, numpy as np, sys
O = "/Volumes/maxone/chartgen/instruments/ifull/"
G = {"start": ["start"], "control": ["control_s0", "control_s1"], "full": ["full_s0", "full_s1"], "full_aug": ["full_aug_s0", "full_aug_s1"]}
J = {r: json.load(open(O + f"eval_{r}.json")) for g in G.values() for r in g}
CLS = ["kick", "snare", "hihat", "ride", "crash", "high_tom", "low_tom"]
def arrs(key, names=None):
    out = {}
    for g, runs in G.items():
        per = []
        for r in runs:
            t = J[r][key]; ns = names or sorted(t)
            per.append((np.array([[t[n]["counts_tp_nest_nref"][c] for c in CLS] for n in ns], float),
                        np.array([t[n]["cym_1to1"] for n in ns], float)))
        out[g] = (np.mean([p[0] for p in per], 0), np.mean([p[1] for p in per], 0))
    return out, (names or sorted(J["start"][key]))
def metrics(c, y):  # c: [T,7,3] tp,nest,nref ; y: [T,3,4]
    s = c.sum(0); ys = y.sum(0); m = {}
    tp, ne, nr = s[:, 0], s[:, 1], s[:, 2]
    P = tp / np.maximum(ne, 1); R = tp / np.maximum(nr, 1); F = 2 * P * R / np.maximum(P + R, 1e-9)
    for i, k in enumerate(CLS): m[k + "_P"], m[k + "_R"], m[k + "_F1"] = P[i], R[i], F[i]
    m["F1"] = 2 * tp.sum() / max(ne.sum() + nr.sum(), 1)
    m["hihat_on_blue"] = ys[0, 1]; m["hihat_as_hihat"] = ys[0, 0]
    return m
KEYS = ["F1", "crash_P", "crash_R", "ride_P", "ride_R", "hihat_R", "hihat_on_blue", "kick_R", "snare_R", "low_tom_F1", "low_tom_P", "high_tom_F1"]
def run(title, key, names=None, B=1000):
    A, ns = arrs(key, names); T = len(ns); rng = np.random.default_rng(0); idx = rng.integers(0, T, (B, T))
    full = {g: metrics(*A[g]) for g in A}
    boot = {g: [metrics(A[g][0][i], A[g][1][i]) for i in idx] for g in A}
    print(f"\n## {title}  ({T} tracks)")
    print("point estimates: " + " | ".join(f"{k}" for k in KEYS))
    for g in A: print(f"  {g:9s} " + " ".join(f"{full[g][k]:.3f}" if 'on_blue' not in k else f"{full[g][k]:.0f}" for k in KEYS))
    for a, b in [("full", "control"), ("full", "start"), ("full_aug", "control"), ("full_aug", "start"), ("full_aug", "full")]:
        print(f"  {a} - {b}:")
        for k in KEYS:
            d = np.array([x[k] - y[k] for x, y in zip(boot[a], boot[b])]); pt = full[a][k] - full[b][k]
            lo, hi = np.percentile(d, [2.5, 97.5]); f = "{:+.0f}" if 'on_blue' in k else "{:+.3f}"
            print(f"     {k:14s} {f.format(pt)} [{f.format(lo)},{f.format(hi)}]" + ("  *" if lo > 0 or hi < 0 else ""))
    # seed spread
    print("  per-seed (run: " + ", ".join(KEYS[:6]) + ")")
    for g, runs in G.items():
        for r in runs:
            t = J[r][key]; ns2 = ns
            c = np.array([[t[n]["counts_tp_nest_nref"][c_] for c_ in CLS] for n in ns2], float); y = np.array([t[n]["cym_1to1"] for n in ns2], float)
            m = metrics(c, y); print(f"     {r:12s} " + " ".join(f"{m[k]:.3f}" for k in KEYS[:6]) + f" hb {m['hihat_on_blue']:.0f}")
run("MDB sep", "mdb_sep_tracks_full")
run("ENST sep all 64, c1 optional", "enst_sep_tracks_c1optional")
names = J["start"]["enst_real_names"]
run("ENST sep real-backing 28, c1 optional", "enst_sep_tracks_c1optional", [n for n in names if n in J["start"]["enst_sep_tracks_c1optional"]])
