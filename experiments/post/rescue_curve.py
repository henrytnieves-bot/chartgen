"""Step 2b: precision / notes-added curve of the fitted rule with time-NMS (min spacing w between added notes), per split, with song-bootstrap CI.
usage: uv run python experiments/post/rescue_curve.py"""
import sys, json
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "src")
import numpy as np
from chartgen import rescue_feats as RF
OUT = "/Volumes/maxone/chartgen/post/rescue/"
J = json.load(open(OUT + "fit.json")); NM = RF.NAMES; n = len(NM); names = NM + ["r_" + x for x in NM]
cols = [names.index(c) for c in J["chosen"]]
def load(s):
    z = np.load(OUT + f"cand_{s}.npz"); A = z["A"]; A = A[A[:, -1] == 0]
    X = A[:, 3:3 + n]; R = A[:, 3 + n:3 + 2 * n]; F = np.hstack([X, R])[:, cols]
    sc = 1 / (1 + np.exp(-(((F - np.array(J["mean"])) / np.array(J["scale"])) @ np.array(J["w"]) + J["b"])))
    fl = A[:, 3 + 2 * n:3 + 2 * n + 6]
    return dict(song=A[:, 0].astype(int), t=A[:, 1], s=sc, any_bg=fl[:, 0] > 0, iso=fl[:, 1] > 0, yel=fl[:, 3] > 0, anyc=fl[:, 2] > 0, ns=len(z["songs"]))
def pick(D, thr, w):
    """per song: greedy by score, accept candidates >= thr at least w seconds from every accepted one."""
    keep = np.zeros(len(D["s"]), bool)
    for si in range(D["ns"]):
        idx = np.flatnonzero((D["song"] == si) & (D["s"] >= thr))
        if len(idx) == 0: continue
        acc = []
        for i in idx[np.argsort(-D["s"][idx], kind="stable")]:
            if all(abs(D["t"][i] - D["t"][j]) >= w for j in acc): acc.append(i)
        keep[acc] = True
    return keep
def summ(D, k, B=300, rng=np.random.default_rng(0)):
    n_ = int(k.sum()); p = D["any_bg"][k].mean() if n_ else float("nan")
    # song-bootstrap CI of precision
    num = np.bincount(D["song"][k], weights=D["any_bg"][k], minlength=D["ns"]); den = np.bincount(D["song"][k], minlength=D["ns"]).astype(float)
    bs = []
    for _ in range(B):
        i = rng.integers(0, D["ns"], D["ns"]); d = den[i].sum(); bs.append(num[i].sum() / d if d else np.nan)
    lo, hi = np.nanpercentile(bs, [5, 95]) if n_ else (np.nan, np.nan)
    return dict(added=n_, per_song=round(n_ / D["ns"], 2), prec=round(float(p), 3), ci90=(round(float(lo), 3), round(float(hi), 3)), prec_iso=round(float(D["iso"][k].mean()), 3) if n_ else None,
                yellow=round(float(D["yel"][k].mean()), 3) if n_ else None, nothing=round(float((~D["anyc"][k]).mean()), 3) if n_ else None)
if __name__ == "__main__":
    S = {s: load(s) for s in ("tune_small", "holdout_small", "val")}; res = {}
    for w in (0.3, 0.5, 0.75, 1.0):
        for thr in (0.10, 0.15, 0.20, 0.24, 0.30, 0.40):
            row = {s: summ(S[s], pick(S[s], thr, w)) for s in S}; res[f"w{w}_thr{thr}"] = row
            print(f"w {w:4} thr {thr:4} | " + " | ".join(f"{s[:4]} +{r['per_song']:5.2f}/song prec {r['prec']:.3f} {r['ci90']} (yel {r['yellow']}, none {r['nothing']})" for s, r in row.items()), flush=True)
    json.dump(res, open(OUT + "curve.json", "w"), indent=1)
