"""Phantom-snare rule grid on tune_small (A and B): drop a snare with no confident backbeat-strength snare within +-S seconds and r < phantom_r."""
import sys; sys.path.insert(0, "experiments/post")
import pickle, itertools, json
from snare_eval_lib import *
T = {k: pickle.load(open(OUT / f"table_{k}_tune_small.pkl", "rb"))["rows"] for k in "AB"}
D = {k: load(k, "tune_small") for k in "AB"}
tm = {k: np.array([r["time"] for r in T[k]]) for k in "AB"}
def anchors(k, S, ap, ar):
    A = D[k]; out = np.zeros(len(A["p"]), int)
    for m in np.unique(A["md5"]):
        ix = np.flatnonzero(A["md5"] == m); t = tm[k][ix]
        good = (A["p"][ix] >= ap) & (A["r"][ix] >= ar); gt = np.sort(t[good])
        out[ix] = np.searchsorted(gt, t + S, "right") - np.searchsorted(gt, t - S, "left") - good
    return out
res = []
for S, ar, ap in itertools.product([3, 6, 10, 15], [-1.0, -1.5, -2.0], [0.9, 0.95]):
    an = {k: anchors(k, S, ap, ar) for k in "AB"}
    for phr in (-0.5, -1.0, -1.5, -2.0, -3.0, 9):
        row = dict(S=S, ar=ar, ap=ap, phr=phr)
        gains = []
        for k in "AB":
            dec = np.where((an[k] <= 0) & (D[k]["r"] < phr), -1, 0)
            e = evaluate(D[k], dec); row[k] = (e["snare_strict"][0], e["snare_strict"][1], e["snare_strict"][2], e["drop_per_song"], e["drop_tp_frac"])
            gains.append(e["snare_strict"][2] - e["snare_before"][2])
        row["gain"] = float(np.mean(gains)); res.append(row)
res.sort(key=lambda x: -x["gain"])
for r in res[:12]: print(r)
json.dump(res, open(OUT / "tune_phantom_grid.json", "w"))
