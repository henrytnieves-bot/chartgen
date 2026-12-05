"""Compare options on tune_small / holdout_small / val (stage on top of the decoded+quantised notes, chart's own beat grid)."""
import sys, json; sys.path.insert(0, "experiments/post")
from crash_eval_lib import *
import crash_thresh as CT
B = PC.PARAMS
CFG = {
 "FINAL (b + bare g.35)": with_(B),
 "(b) any lo.65": with_(B, score="any", lo=0.65, bias=1.0),
 "(b-lo.55)": with_(B, score="any", lo=0.55, bias=1.0),
 "bare-only g.30": with_(B, score="g", lo=2.0, bias=1.0, bare_on=True, bare_pdrum=0.1, bare_lo_bare=0.30),
 "(b)+bare any.50": with_(B, score="any", lo=0.65, bias=1.0, bare_on=True, bare_pdrum=0.05, bare_lo_bare=0.50),
 "(c) any .65/.45 sec": with_(B, score="any", lo=0.65, bias=1.0, sec_on=True, sec_lo_sec=0.45, sec_max_tk=0, sec_min_sub=10, sec_radius_s=2.0),
}
TH_A = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.65, 0.55, 0.40], np.float32)
out = {}
for split in ("tune_small", "holdout_small", "val"):
    S = prepare(split); n_ = len(S)
    r = {}
    s, m = counts(S, [sg["base"] for sg in S]); r["base"] = summary(s, m); r["base"]["added"] = 0
    SA = prepare(split, TH_A); s, m = counts(SA, [sg["base"] for sg in SA]); r["(a) th b.65 g.40"] = summary(s, m)
    r["(a) th b.65 g.40"]["added"] = sum(len(x["base"]) for x in SA) - sum(len(x["base"]) for x in S)
    for k, p in CFG.items():
        o = run_stage(S, p); s, m = counts(S, o); r[k] = summary(s, m); r[k]["added"] = sum(map(len, o)) - sum(len(x["base"]) for x in S)
    out[split] = {"n_songs": n_, **r}
    print("==", split, n_, "songs")
    for k, v in r.items():
        print(f"{k:22s} merged {v['f1_merged']:.5f} strict {v['f1_strict']:.5f} cym(b|g) P/R/F {v['cym_bg_PRF']} crash {v['crash_strict_PRF']} ride {v['ride_strict_PRF']} added {v['added']}", flush=True)
json.dump(out, open("/Volumes/maxone/chartgen/post/crash/cmp_results.json", "w"), indent=1, default=float)
