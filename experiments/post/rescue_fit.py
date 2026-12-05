"""Step 2: fit a small transparent logistic rule on tune_small candidates (positive = isolated human blue/green within 50 ms, negative = no human
cymbal of any colour within 50 ms), forward-selecting <= 6 features by song-grouped CV average precision; report holdout_small / val curves.
usage: uv run python experiments/post/rescue_fit.py"""
import sys, json
sys.path.insert(0, "src")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.ensemble import HistGradientBoostingClassifier
from chartgen import rescue_feats as RF
OUT = "/Volumes/maxone/chartgen/post/rescue/"
NM = RF.NAMES; n = len(NM)
def load(s):
    z = np.load(OUT + f"cand_{s}.npz"); A = z["A"]; A = A[A[:, -1] == 0]  # drop candidates post_rescue would refuse (cymbal / green lane / two hands on the tick)
    d = dict(song=A[:, 0].astype(int), t=A[:, 1], X=A[:, 3:3 + n], R=A[:, 3 + n:3 + 2 * n], fl=A[:, 3 + 2 * n:3 + 2 * n + 6], pm=A[:, 3 + 2 * n + 6:3 + 2 * n + 9], ns=len(z["songs"]), dur=z["dur"])
    d["F"] = np.hstack([d["X"], d["R"]]); d["names"] = NM + ["r_" + x for x in NM]
    f = d["fl"]; d["pos"] = f[:, 1] > 0; d["neg"] = f[:, 2] == 0; d["any_bg"] = f[:, 0] > 0
    return d
T = load("tune_small"); H = load("holdout_small"); V = load("val")
mk = lambda C=1.0: make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
sel = T["pos"] | T["neg"]; y = T["pos"][sel].astype(int); g = T["song"][sel]
print(f"tune_small: candidates {len(T['t'])}, used {sel.sum()}, positive {y.sum()} ({100*y.mean():.2f}%), excluded (yellow / ride-run b/g) {len(T['t'])-sel.sum()}")
def cvap(cols):
    p = np.zeros(len(y)); Z = T["F"][sel][:, cols]
    for tr, te in GroupKFold(5).split(Z, y, g):
        m = mk().fit(Z[tr], y[tr]); p[te] = m.predict_proba(Z[te])[:, 1]
    return average_precision_score(y, p), roc_auc_score(y, p)
chosen = []; hist = []
for step in range(6):
    best = None
    for j in range(2 * n):
        if j in chosen: continue
        ap, auc = cvap(chosen + [j])
        if best is None or ap > best[0]: best = (ap, auc, j)
    chosen.append(best[2]); hist.append((T["names"][best[2]], round(best[0], 4), round(best[1], 3))); print("add", hist[-1], flush=True)
base_ap = y.mean(); print("base rate (random AP)", round(base_ap, 4))
# ceiling: gradient boosting on all 24 spectral features (+ with the model's own cymbal probabilities)
def gbm(cols_extra):
    Z = np.hstack([T["F"][sel]] + ([T["pm"][sel]] if cols_extra else [])); p = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(Z, y, g):
        m = HistGradientBoostingClassifier(max_depth=4, max_iter=200, learning_rate=0.06, random_state=0).fit(Z[tr], y[tr]); p[te] = m.predict_proba(Z[te])[:, 1]
    return round(average_precision_score(y, p), 4), round(roc_auc_score(y, p), 3)
print("GBM ceiling, 24 spectral features: AP/AUC", gbm(False), "| + model p(y,b,g)", gbm(True), flush=True)
final = mk().fit(T["F"][sel][:, chosen], y)
sc = final.named_steps["standardscaler"]; lr = final.named_steps["logisticregression"]
coef = {T["names"][c]: round(float(w), 3) for c, w in zip(chosen, lr.coef_[0])}
print("chosen", [T["names"][c] for c in chosen], "coef (standardised)", coef, "intercept", round(float(lr.intercept_[0]), 3))
def evalset(D, name, rule=final):
    s = rule.predict_proba(D["F"][:, chosen])[:, 1]; sl = D["pos"] | D["neg"]
    r = dict(n=int(len(s)), n_pos=int(D["pos"].sum()), auc=round(float(roc_auc_score(D["pos"][sl], s[sl])), 3), ap=round(float(average_precision_score(D["pos"][sl], s[sl])), 4), base=round(float(D["pos"][sl].mean()), 4))
    o = np.argsort(-s); curve = []
    for k_per_song in (0.1, 0.25, 0.5, 1, 2, 4):
        k = int(k_per_song * D["ns"]); top = o[:k]
        curve.append(dict(notes_per_song=k_per_song, k=k, thr=round(float(s[top[-1]]), 4), prec_any_bg=round(float(D["any_bg"][top].mean()), 3), prec_iso_bg=round(float(D["pos"][top].mean()), 3),
                          frac_yellow=round(float((D["fl"][top, 3] > 0).mean()), 3), frac_nothing=round(float((D["fl"][top, 2] == 0).mean()), 3)))
    r["curve"] = curve; print(name, json.dumps({k: v for k, v in r.items() if k != "curve"})); [print("   ", c) for c in curve]
    return r
res = {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "w": lr.coef_[0].tolist(), "b": float(lr.intercept_[0]), "chosen": [T["names"][c] for c in chosen], "coef": coef, "hist": hist, "tune": evalset(T, "tune_small (fit set)"), "holdout": evalset(H, "holdout_small"), "val": evalset(V, "val (report-only)")}
json.dump(res, open(OUT + "fit.json", "w"), indent=1)
