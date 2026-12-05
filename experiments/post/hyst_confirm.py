"""Shortlisted rule sets on tune_small / holdout_small / val (stage in isolation, chart grid).  -> hyst/confirm_<split>.json"""
import sys, json
sys.path.insert(0, "experiments/post")
import hyst_sim as S
R1 = {"need": ["bare", "lattice"], "lo": 0.30}
R2 = {"need": ["selfrun", "nohat"], "lo": 0.35}
R3 = {"need": ["selfrun"], "lo": 0.35}
R4 = {"need": ["bare", "lattice"], "lo": 0.35}
CFG = {"A bare+lattice lo.30": dict(rules=[R1]), "B selfrun6+nohat": dict(rules=[R2], run_n=6), "B5 selfrun5+nohat": dict(rules=[R2], run_n=5),
       "C selfrun5 (hat replaced)": dict(rules=[R3], run_n=5), "D A or B": dict(rules=[R1, R2], run_n=6), "E A or C": dict(rules=[R1, R3], run_n=5),
       "F bare+lattice lo.35": dict(rules=[R4]), "G bare lo.35": dict(rules=[{"need": ["bare"], "lo": 0.35}])}
for split in sys.argv[1:] or ["tune_small", "holdout_small", "val"]:
    S_ = S.prepare(split); base = S.run(S_, None); res = {"off": base}
    print("==", split, base["songs"], "songs  off merged", base["f1_merged"], "strict", base["f1_strict"], flush=True)
    for nm, kw in CFG.items():
        r = S.run(S_, S.with_(**kw)); res[nm] = r
        print(f"{nm:28s} dM {r['f1_merged']-base['f1_merged']:+.5f} dS {r['f1_strict']-base['f1_strict']:+.5f} add {r['add']:5d} ({r['add']/r['songs']:.2f}/song) green {r['add_green']}/{r['add']} bg {r['add_bg']}/{r['add']} rep y {r['rep_y']} b {r['rep_b']}", flush=True)
    for lo in (0.30, 0.35, 0.40, 0.44):
        r = S.run(S_, None, th_low=lo); res[f"plain g thr {lo}"] = r
        print(f"{'plain g threshold '+str(lo):28s} dM {r['f1_merged']-base['f1_merged']:+.5f} dS {r['f1_strict']-base['f1_strict']:+.5f} notes {r['notes']-base['notes']:+d}", flush=True)
    json.dump(res, open(S.OUT / f"confirm_{split}.json", "w"), indent=1)
