"""Tables + paired bootstrap over tracks from ifull eval JSONs.
Usage: uv run python experiments/instr/ifull_report.py [--dir D] [--tag T] [--base LABEL] [--boot 2000] ENTRY ...
  ENTRY = run name (e.g. start, control_s0) or label=run1,run2,... (group: seed mean of the run numbers / counts, e.g. control=control_s0,control_s1).
  Reads <dir>/eval_<run>[_<tag>].json. Bootstrap: tracks resampled with replacement (same resample for all entries), 95% interval of ENTRY minus BASE
  (default: the first entry) for overall F1, per-class F1 and the one-to-one cymbal confusion cells; counts are over the resampled tracks.
"""
import argparse, json
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("entries", nargs="+"); ap.add_argument("--dir", default="/Volumes/maxone/chartgen/instruments/ifull")
ap.add_argument("--tag", default=""); ap.add_argument("--base", default=None); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
suf = f"_{a.tag}" if a.tag else ""
E = {}
for e in a.entries:
    label, runs = (e.split("=")[0], e.split("=")[1].split(",")) if "=" in e else (e, [e])
    E[label] = [json.load(open(f"{a.dir}/eval_{r}{suf}.json")) for r in runs]
base = a.base or a.entries[0].split("=")[0]
CLS = ["kick", "snare", "high_tom", "low_tom", "hihat", "ride", "crash"]
CELLS = {"hihat_as_hihat": (0, 0), "hihat_on_blue": (0, 1), "hihat_on_green": (0, 2), "hihat_missed": (0, 3), "ride_as_ride": (1, 1), "ride_as_crash": (1, 2),
         "crash_as_crash": (2, 2), "crash_on_blue": (2, 1)}
SETS = [("MDB sep", "mdb_sep", None), ("MDB clean", "mdb_clean", None), ("ENST sep all 64, c1 optional (headline)", "enst_sep_c1optional", "enst_sep_tracks_c1optional"),
        ("ENST sep real-backing 28, c1 optional", "enst_sep_real_c1optional", "enst_sep_tracks_c1optional"),
        ("ENST sep all 64, c1 crash", "enst_sep_c1crash", "enst_sep_tracks_c1crash"), ("ENST sep real-backing 28, c1 crash", "enst_sep_real_c1crash", "enst_sep_tracks_c1crash")]
def mean_over(rs, f): return float(np.mean([f(r) for r in rs]))
def prf(tp, ne, nr):
    p = tp / ne if ne else 0.0; r = tp / nr if nr else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)

print("=" * 30, "summary (group = mean over its runs)")
for lab, rs in E.items():
    n = len(rs); print(f"\n######## {lab}  ({n} run{'s' if n > 1 else ''}; SFull cache songs in dev pool: {sorted({r['pool']['sfull_n_songs'] for r in rs})}, sfull dev {sorted({r['pool']['sfull_n_dev'] for r in rs})})")
    for nm, key, _ in SETS:
        f1 = [r[key]["f1"] for r in rs]; x = rs[0][key]
        print(f"{nm}: F1 {np.mean(f1):.4f}" + (f" (runs {', '.join(f'{v:.4f}' for v in f1)})" if n > 1 else ""))
        for c in CLS:
            d = [r[key]["per_class"][c] for r in rs]
            if d[0]["n_ref"] == 0 and d[0]["n_est"] == 0: continue
            print(f"    {c:9s} P {np.mean([q['p'] for q in d]):.3f} R {np.mean([q['r'] for q in d]):.3f} F1 {np.mean([q['f1'] for q in d]):.3f}  n_ref {d[0]['n_ref']} n_est {np.mean([q['n_est'] for q in d]):.0f}")
        M = np.mean([r[key]["cym_1to1"] for r in rs], 0)
        print("    cym_1to1 (rows hihat/ride/crash; cols hihat/ride/crash/none):", np.round(M, 1).tolist())
    for key in ("all", "egmd", "star"):
        d = [r["instdev_sep"].get(key) for r in rs]
        if d[0] is None: continue
        print(f"inst dev sep {key} ({d[0]['n_songs']} songs): F1 {np.mean([q['f1'] for q in d]):.4f}  cym_1to1 {np.round(np.mean([q['cym_1to1'] for q in d], 0), 1).tolist()}  cym(nearest) {np.round(np.mean([q['cym_confusion'] for q in d], 0), 1).tolist()}")
        print("     per-class F1", {k: round(float(np.mean([q["per_class_f1"][k] for q in d])), 3) for k in d[0]["per_class_f1"]})
    cv = [r["chart_val"] for r in rs]
    print(f"chart val ({cv[0]['n_songs']} songs): strict8 {np.mean([q['a_strict8'] for q in cv]):.4f}  tom-merged {np.mean([q['b_tom_merged'] for q in cv]):.4f}  tom+cym-merged {np.mean([q['c_tom_and_cym_merged'] for q in cv]):.4f}")
    print("     strict per-class F1", {k: round(float(np.mean([q["per_class_a"][k] for q in cv])), 4) for k in cv[0]["per_class_a"]})

print("\n" + "=" * 30, f"paired bootstrap over tracks ({a.boot} resamples), entry minus {base}; 95% interval")
rng = np.random.default_rng(0)
def trackdata(rs, tkey):
    names = sorted(rs[0][tkey]); cnt = np.zeros((len(names), len(CLS), 3)); cym = np.zeros((len(names), 3, 4))
    for r in rs:
        for i, n in enumerate(names):
            t = r[tkey][n]; cnt[i] += [t["counts_tp_nest_nref"][c] for c in CLS]; cym[i] += t["cym_1to1"]
    return names, cnt / len(rs), cym / len(rs)
def stats(cnt, cym, idx):
    tot = cnt[idx].sum(1)                         # [B, cls, 3]
    out = {"F1": prf(*tot.sum(1).T)[2] if False else None}
    p = np.where(tot[..., 1].sum(1) > 0, tot[..., 0].sum(1) / np.maximum(tot[..., 1].sum(1), 1), 0); r = tot[..., 0].sum(1) / np.maximum(tot[..., 2].sum(1), 1)
    out = {"F1": 2 * p * r / np.maximum(p + r, 1e-9)}
    for k, c in enumerate(CLS):
        if c in ("hihat", "ride", "crash", "kick", "snare"):
            pp = tot[:, k, 0] / np.maximum(tot[:, k, 1], 1); rr = tot[:, k, 0] / np.maximum(tot[:, k, 2], 1)
            out[f"{c} F1"] = 2 * pp * rr / np.maximum(pp + rr, 1e-9)
            if c in ("crash", "ride", "hihat"): out[f"{c} P"] = pp; out[f"{c} R"] = rr
    cs = cym[idx].sum(1)
    for n, (i, j) in CELLS.items(): out[n] = cs[:, i, j]
    return out
for nm, key, tkey in SETS:
    if tkey is None: tkey = key + "_tracks_full"
    names, _, _ = trackdata(E[base], tkey)
    if "real" in key:
        names = [n for n in names if n in set(E[base][0]["enst_real_names"])]
    idxall = rng.integers(0, len(names), (a.boot, len(names)))
    print(f"\n-- {nm}: {len(names)} tracks")
    tb = {lab: trackdata(rs, tkey) for lab, rs in E.items()}
    sel = lambda lab: (lambda n, c, y: (c[[n.index(x) for x in names]], y[[n.index(x) for x in names]]))(*tb[lab])
    cb, yb = sel(base); sb = stats(cb, yb, idxall); s0 = stats(cb, yb, np.arange(len(names))[None])
    for lab in E:
        c_, y_ = sel(lab); s = stats(c_, y_, idxall); s1 = stats(c_, y_, np.arange(len(names))[None]); parts = []
        for k in s:
            d = s[k] - sb[k]; lo, hi = np.percentile(d, [2.5, 97.5]); pt = s1[k][0] - s0[k][0]
            fmt = (lambda v: f"{v:+.0f}") if k in CELLS else (lambda v: f"{v:+.3f}")
            parts.append(f"{k} {s1[k][0]:.0f}" if k in CELLS else f"{k} {s1[k][0]:.3f}")
            parts[-1] += f" ({fmt(pt)} [{fmt(lo)},{fmt(hi)}])" if lab != base else ""
        print(f"  {lab}: " + " | ".join(parts))
