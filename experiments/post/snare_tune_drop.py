"""Grid for the DROP rules on tune_small (A and B jointly): maximise mean snare-F1 gain with limited recall loss."""
import sys; sys.path.insert(0, "experiments/post")
import itertools, json
from snare_eval_lib import *
from snare_lib import OUT
from dataclasses import replace
D = {k: load(k, "tune_small") for k in "AB"}
res = []
base = ps.Params(ghost_min=99)
def score(prm, k):
    dec = ps.decide(ftd(D[k]), prm); e = evaluate(D[k], dec); return e
for dr, dp, phr in itertools.product([-9, -4, -3, -2.5, -2, -1.5, -1], [0.0, 0.88, 0.9, 0.92, 0.94, 0.96, 0.98, 0.99], [-9, -3, -2, -1.5, -1, -0.5]):
    if dr == -9 and dp > 0: continue
    if dp == 0.0 and dr != -9: continue
    prm = replace(base, drop_r=dr, drop_p=dp, phantom_r=phr)
    eA, eB = score(prm, "A"), score(prm, "B")
    res.append(dict(drop_r=dr, drop_p=dp, phantom_r=phr, fA=eA["snare_strict"], fB=eB["snare_strict"], dA=eA["drop_per_song"], dB=eB["drop_per_song"], oA=eA["overall_f1"], oB=eB["overall_f1"],
                    gain=(eA["snare_strict"][2] - eA["snare_before"][2] + eB["snare_strict"][2] - eB["snare_before"][2]) / 2, dtp=(eA["drop_tp_frac"], eB["drop_tp_frac"])))
res.sort(key=lambda x: -x["gain"])
print("before", score(base, "A")["snare_before"], score(base, "B")["snare_before"])
for r in res[:15]: print(r)
json.dump(res, open(OUT / "tune_drop_grid.json", "w"))
