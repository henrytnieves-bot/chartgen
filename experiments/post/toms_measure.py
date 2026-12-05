"""Step 1+2: tom statistics of human charts and of model output (A,B) on a split. usage: toms_measure.py [tune_small]"""
import sys, json, collections
import toms_lib as L
import numpy as np
from chartgen.labels import Pad

split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
c, by = L.SL.corpus()
ms = L.md5s(split)
H = collections.Counter(); n_h = 0
for m in ms:
    s = by[m]; n_h += 1
    H += L.hit_stats(L.groups_from_arrays(s["expert_times"], s["expert_pads"]))
def show(C, name):
    tn = C["tom_notes"]
    print(f"\n== {name}: tom notes {tn}, tom hits {C['tom_hits']}")
    print(f"  tom notes in 1/2/3-tom hits: {C['notes_in_1']} / {C['notes_in_2']} ({100*C['notes_in_2']/tn:.1f}%) / {C['notes_in_3']} ({100*C['notes_in_3']/tn:.1f}%); stacked share {100*(C['notes_in_2']+C['notes_in_3'])/tn:.1f}%")
    print("  pairs (hits):", {k[5:]: v for k, v in C.items() if k.startswith("pair_")})
    st = sum(C[f"hits_{k}"] for k in (2, 3))
    print("  stacked hit position:", {p: f"{C['pos_'+p]} ({100*C['pos_'+p]/max(1,st):.0f}% of stacked; base rate all tom hits {100*C['pos_all_'+p]/C['tom_hits']:.0f}%; stacked share in that pos {100*C['pos_'+p]/max(1,C['pos_all_'+p]):.0f}%)" for p in ("iso", "start", "mid", "end")})
    steps = C["step_stay"] + C["step_down"] + C["step_up"]
    print(f"  consecutive single-tom steps in runs: n={steps} stay {100*C['step_stay']/steps:.1f}% down(Y>B>G) {100*C['step_down']/steps:.1f}% up {100*C['step_up']/steps:.1f}%")
    print("  transitions:", {k[3:]: v for k, v in sorted(C.items()) if k.startswith("tr_")})
    print(f"  tom notes sharing hit with snare: {C['tom_notes_snare']} ({100*C['tom_notes_snare']/tn:.1f}%); hits with snare {C['tom_hits_snare']} ({100*C['tom_hits_snare']/C['tom_hits']:.1f}% of tom hits); with kick {100*C['tom_hits_kick']/C['tom_hits']:.1f}%")
show(H, f"HUMAN {split} ({n_h} songs)")
res = {"human": dict(H)}
for key in "AB":
    M = collections.Counter(); X = collections.Counter(); used = 0
    for m in ms:
        r = L.load(key, m)
        if r is None: continue
        notes, ctx, ref = r; used += 1
        g = L.groups_from_notes(notes)
        M += L.hit_stats(g)
        ht = [(t, [p for p in ps if p in L.TOMS]) for t, ps in L.groups_from_arrays(ref.times, ref.pads)]
        ht = [x for x in ht if x[1]]; tt = np.array([t for t, _ in ht])
        for t, ps in g:
            tp = [p for p in ps if p in L.TOMS]
            if len(tp) < 2: continue
            i = np.searchsorted(tt, t - 0.05, "left"); j = np.searchsorted(tt, t + 0.05, "right")
            hp = sorted({p for _, q in ht[i:j] for p in q})
            X["stacked"] += 1
            if len(hp) == 0: X["human_none"] += 1
            elif len(hp) >= 2: X["human_two+"] += 1; X["human_two_same_set"] += (hp == tp)
            else:
                X["human_one"] += 1; X["human_one_in_model_pair"] += (hp[0] in tp)
                X["one_is_" + "YBG"[L.LANE[hp[0]]]] += 1
                if len(tp) == 2: X["one_pair_" + "".join("YBG"[L.LANE[p]] for p in tp) + "_human_" + "YBG"[L.LANE[hp[0]]]] += 1
    show(M, f"MODEL {key} ({used} songs)")
    print("  stacked model hits vs human (+-50ms):", dict(X))
    res[key] = {"model": dict(M), "vs_human": dict(X)}
(L.OUT / f"measure_{split}.json").write_text(json.dumps(res, indent=1))
