"""Step 3a / 4: full post-processing chain (infer.STAGES) with and without the crashrun stage in front, on tune_small / holdout_small / val
(report-only), plus the plain lower g_cym threshold comparison.  -> /Volumes/maxone/chartgen/post/hyst/eval_<split>.json"""
import sys, json
sys.path.insert(0, "experiments/post")
import hyst_sim as S
from chartgen import infer, post_crashrun as H
CH = infer.STAGES
for split in sys.argv[1:] or ["tune_small", "holdout_small", "val"]:
    S_ = S.prepare(split); res = {}
    for nm, kw in (("off", dict(params=None)), ("crashrun (bare only)", dict(params=H.PARAMS_BARE)), ("crashrun (default: bare + runs)", dict(params=H.PARAMS)),
                   ("plain g thr 0.30", dict(params=None, th_low=0.30)), ("plain g thr 0.40", dict(params=None, th_low=0.40))):
        r = S.run(S_, chain=CH, **kw); res[nm] = r
        b = res["off"]
        print(f"{split:14s} {nm:30s} songs {r['songs']} strict {r['f1_strict']:.5f} ({r['f1_strict']-b['f1_strict']:+.5f}) merged {r['f1_merged']:.5f} ({r['f1_merged']-b['f1_merged']:+.5f}) notes {r['notes']-b['notes']:+d}"
              f" ({(r['notes']-b['notes'])/r['songs']:+.2f}/song) crashPRF {r['crash_PRF']} ridePRF {r['ride_PRF']} hatPRF {r['hat_PRF']} | added {r['add']} green {r['add_green']} b|g {r['add_bg']} onHumanHat {r['add_hat']} onHumanRide {r['add_ride']} none {r['add_none']}"
              f" | replaced hat {r['rep_y']} (human hat {r['rep_y_hum_hat']} green {r['rep_y_hum_green']} ride {r['rep_y_hum_ride']}) ride {r['rep_b']} (human ride {r['rep_b_hum_ride']} green {r['rep_b_hum_green']} hat {r['rep_b_hum_hat']})", flush=True)
    json.dump(res, open(S.OUT / f"eval_{split}.json", "w"), indent=1)
