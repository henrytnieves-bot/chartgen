"""Phantom rule v2 grid on tune_small: drop snare if (no snare with p >= ap [and r >= ar] within +-S s) and r < phr and p < cap_p.
Break-even: a drop only helps snare F1 if more than about F1/2 (~45%) of the dropped notes are false positives, so rank by gain and require that margin in A and B."""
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
for S, ar, ap in itertools.product([4, 8, 15], [-9.0, -3.0, -1.5], [0.8, 0.9]):
    an = {k: anchors(k, S, ap, ar) for k in "AB"}
    for phr, cap in itertools.product((-2.0, -1.0, 0.0, 99), (0.9, 0.95, 0.98, 1.1)):
        row = dict(S=S, ar=ar, ap=ap, phr=phr, cap=cap); gains = []; dtp = []; dps = []
        for k in "AB":
            dec = np.where((an[k] <= 0) & (D[k]["r"] < phr) & (D[k]["p"] < cap), -1, 0)
            e = evaluate(D[k], dec); gains.append(e["snare_strict"][2] - e["snare_before"][2]); dtp.append(e["drop_tp_frac"]); dps.append(e["drop_per_song"])
        row.update(gain=float(np.mean(gains)), dtp=dtp, drops=dps); res.append(row)
ok = [r for r in res if max(r["dtp"]) <= 0.35 and min(r["drops"]) >= 0.3]
ok.sort(key=lambda x: -x["gain"])
print("candidates with <=35% of drops being real snares in both A and B, >=0.3 drops/song:")
for r in ok[:12]: print(r)
json.dump(res, open(OUT / "tune_phantom2_grid.json", "w"))
