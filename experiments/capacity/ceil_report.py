"""Step 3: aggregate scores + disagreement taxonomy from scored.pkl."""
import sys, pickle, json, collections
from pathlib import Path
import numpy as np
OUT = Path("/Volumes/maxone/chartgen/capacity/ceil")
rows = pickle.load(open(OUT / "scored.pkl", "rb")); charts = pickle.load(open(OUT / "charts.pkl", "rb"))
use = [r for r in rows if not r["gate"]]
NAMES = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]
LANE = [0, 1, 2, 2, 3, 3, 4, 4]; ISCYM = [0, 0, 0, 1, 0, 1, 0, 1]
OFFICIAL = ("harmonix", "neversoft", "rock band", "rockband")
def is_off(c): return any(o in (c or "").lower() for o in OFFICIAL)
for r in use: r["official"] = is_off(r["charter_a"]) or is_off(r["charter_b"])
# near-identical (derived/copied) flag
for r in use: r["copy"] = r["exp:strict8"] > 0.97
def q(x): x = np.array(x); return dict(n=len(x), mean=round(float(x.mean()), 3), median=round(float(np.median(x)), 3), q1=round(float(np.percentile(x, 25)), 3), q3=round(float(np.percentile(x, 75)), 3), min=round(float(x.min()), 3), max=round(float(x.max()), 3))
def pooled(rs, key):
    tp = ne = nr = 0
    for r in rs:
        for c, (a, b, d) in r[key].items(): tp += a; ne += b; nr += d
    p = tp / ne; rc = tp / nr; return round(2 * p * rc / (p + rc), 3)
def tables(rs, tag):
    out = {}
    for kk in ("exp", "k2"):
        for v in ("strict8", "lowtom_merged", "lowtom+bgcym", "lowtom+allcym", "lane5", "lanefree"):
            out[f"{kk}:{v}"] = dict(per_pair=q([r[f"{kk}:{v}"] for r in rs]), pooled=pooled(rs, f"{kk}:{v}:cnt"))
    pc = collections.defaultdict(lambda: np.zeros(3, int))
    for r in rs:
        for c, x in r["perclass_strict"].items(): pc[c] += np.array(x)
    out["per_class_strict_F1(tp,nA,nB)"] = {c: (round(2 * v[0] / (v[1] + v[2]), 3) if v[1] + v[2] else None, v.tolist()) for c, v in pc.items()}
    # per-class under lowtom+bgcym merging
    pc = collections.defaultdict(lambda: np.zeros(3, int))
    for r in rs:
        for c, x in r["exp:lowtom+bgcym:cnt"].items(): pc[c] += np.array(x)
    nm = {0: "kick", 1: "snare", 2: "y_tom", 3: "y_cym", 4: "low_tom(b+g)", 5: "b+g_cym"}
    out["per_class_lowtom+bgcym"] = {nm[c]: (round(2 * v[0] / (v[1] + v[2]), 3), v.tolist()) for c, v in sorted(pc.items())}
    pc = collections.defaultdict(lambda: np.zeros(3, int))
    for r in rs:
        for c, x in r["exp:lanefree:cnt"].items(): pc[c] += np.array(x)
    nm = {0: "kick", 1: "snare", 2: "any_tom", 3: "any_cym"}
    out["per_class_lanefree"] = {nm[c]: (round(2 * v[0] / (v[1] + v[2]), 3), v.tolist()) for c, v in sorted(pc.items())}
    return out

def greedy(ta, tb, tol=0.05):
    """matched index arrays (same greedy rule as events.match_count) for sorted time arrays"""
    i = j = 0; ma = np.zeros(len(ta), bool); mb = np.zeros(len(tb), bool)
    while i < len(ta) and j < len(tb):
        d = ta[i] - tb[j]
        if abs(d) <= tol: ma[i] = mb[j] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return ma, mb

def taxonomy(rs):
    """Unmatched notes (strict 8-class, 50 ms): pair each with an unmatched note of the other chart within 50 ms."""
    cat = collections.Counter(); conf = collections.Counter(); ins = collections.Counter(); tot = 0; nmatch = 0
    for r in rs:
        A, B = charts[r["a"]], charts[r["b"]]
        ta, pa, tb, pb = A["times"] + r["_d"], A["pads"].astype(int), B["times"], B["pads"].astype(int)
        ua, ub = [], []
        for c in range(8):
            ia, ib = np.where(pa == c)[0], np.where(pb == c)[0]
            oa, ob = ia[np.argsort(ta[ia])], ib[np.argsort(tb[ib])]
            ma, mb = greedy(ta[oa], tb[ob]); nmatch += ma.sum()
            ua += list(oa[~ma]); ub += list(ob[~mb])
        ua = sorted(ua, key=lambda i: ta[i]); ub = sorted(ub, key=lambda i: tb[i]); used = set()
        tb_u = np.array([tb[j] for j in ub])
        for i in ua:
            best = None
            if len(ub):
                k = np.searchsorted(tb_u, ta[i])
                for kk in (k - 1, k, k + 1):
                    if 0 <= kk < len(ub) and ub[kk] not in used and abs(tb_u[kk] - ta[i]) <= 0.05 and (best is None or abs(tb_u[kk] - ta[i]) < abs(tb_u[best] - ta[i])): best = kk
            if best is None: ins[("A_only", NAMES[pa[i]])] += 1; continue
            j = ub[best]; used.add(j); ca, cb = pa[i], pb[j]
            conf[(NAMES[ca], NAMES[cb])] += 1
            if LANE[ca] == LANE[cb] and ISCYM[ca] != ISCYM[cb]: cat["tom_vs_cymbal_same_lane"] += 1
            elif ISCYM[ca] and ISCYM[cb] and LANE[ca] != LANE[cb]: cat["cymbal_colour"] += 1
            elif not ISCYM[ca] and not ISCYM[cb] and ca > 1 and cb > 1: cat["tom_lane"] += 1
            elif ISCYM[ca] and ca == 3 and cb == 1 or ISCYM[cb] and cb == 3 and ca == 1: cat["snare_vs_yellow_cymbal"] += 1
            else: cat["other_class_swap"] += 1
        for j in ub:
            if j not in used: ins[("B_only", NAMES[pb[j]])] += 1
        tot += len(ta) + len(tb)
    return dict(matched_notes=int(nmatch), swap_categories=dict(cat), top_confusions=[(f"{a}->{b}", n) for (a, b), n in conf.most_common(12)],
                insertions={f"{k[0]}:{k[1]}": v for k, v in sorted(ins.items())})

def meta(rs):
    gh = lambda r, s: charts[r[s]]["ghost"] + charts[r[s]]["accent"]
    return dict(n=len(rs), charts_with_dyn=sum(gh(r, "a") > 0 for r in rs) + sum(gh(r, "b") > 0 for r in rs), charts_total=2 * len(rs),
                pairs_dyn_mismatch=sum((gh(r, "a") > 0) != (gh(r, "b") > 0) for r in rs),
                pairs_k2_mismatch=sum((r["k2_a"] > 0) != (r["k2_b"] > 0) for r in rs), charts_with_k2=sum(r["k2_a"] > 0 for r in rs) + sum(r["k2_b"] > 0 for r in rs),
                note_counts_ratio_median=round(float(np.median([max(r["n_a"], r["n_b"]) / min(r["n_a"], r["n_b"]) for r in rs])), 3),
                audio_envcorr_median=round(float(np.median([r["env_corr"] for r in rs if r.get("env_corr") is not None])), 3))
rep = dict(gate_counts=dict(collections.Counter(r["gate"] for r in rows)), n_candidates_usable_before_gate=len(rows))
groups = {"strict_tier_dur<=1s": [r for r in use if r["tier"]=="strict"], "all_usable": use, "excluding_near_copies(F1>0.97)": [r for r in use if not r["copy"]], "official_involved": [r for r in use if r["official"]],
          "community_only": [r for r in use if not r["official"]], "community_only_no_copies": [r for r in use if not r["official"] and not r["copy"]]}
for g, rs in groups.items():
    if len(rs) >= 1: rep[g] = dict(meta=meta(rs), scores=tables(rs, g), taxonomy=taxonomy(rs)) if len(rs) >= 3 else dict(n=len(rs), note="too few")
# by dyn mismatch & k2 mismatch
nc = groups["excluding_near_copies(F1>0.97)"]
rep["same_dynamics_status"] = {k: q([r["exp:strict8"] for r in nc if m(r)]) for k, m in {
    "both_no_dyn": lambda r: charts[r["a"]]["ghost"] + charts[r["a"]]["accent"] + charts[r["b"]]["ghost"] + charts[r["b"]]["accent"] == 0,
    "any_dyn": lambda r: charts[r["a"]]["ghost"] + charts[r["a"]]["accent"] + charts[r["b"]]["ghost"] + charts[r["b"]]["accent"] > 0}.items()}
rep["pair_list"] = [dict(artist=r["artist"], name=r["name"], ca=r["charter_a"], cb=r["charter_b"], strict=round(r["exp:strict8"], 3), lowtom_bg=round(r["exp:lowtom+bgcym"], 3), lanefree=round(r["exp:lanefree"], 3),
                         k2=round(r["k2:strict8"], 3), n=(r["n_a"], r["n_b"]), off=round(r["_d"], 3), drift=r["drift_s"], env=r.get("env_corr"), fmt=(r["fmt_a"], r["fmt_b"])) for r in use]
json.dump(rep, open(OUT / "report.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in rep.items() if k != "pair_list"}, indent=1, default=float)[:12000])
