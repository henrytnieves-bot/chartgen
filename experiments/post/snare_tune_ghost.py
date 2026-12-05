"""Fit the ghost-vs-normal score on tune_small (A+B): matched predicted snares in songs whose human chart marks >= 10 ghosts. Report CV by song."""
import sys; sys.path.insert(0, "experiments/post")
import json
from snare_eval_lib import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
def XY(A):
    s = (A["dyn"] >= 0) & (A["gt_ghosts"] >= 10)
    r = np.clip(A["r"], -6, 2)[s]; pl = -np.log10(np.maximum(1 - A["p"][s], 1e-3)); pos = A["pos"][s]
    X = np.c_[r, pl, pos == 1, pos == 2, pos == 3].astype(float)
    return X, A["dyn"][s] == 1, A["md5"][s]
Xs, ys, gs = zip(*[XY(load(k, "tune_small")) for k in "AB"])
X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
print("rows", len(y), "ghost", y.sum(), "songs", len(set(g)))
pred = np.zeros(len(y))
for tr, te in GroupKFold(5).split(X, y, g):
    pred[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
print("CV AUC", round(roc_auc_score(y, pred), 3))
m = LogisticRegression(max_iter=1000).fit(X, y)
c = m.coef_[0]; b = float(m.intercept_[0])
print("coef r,pl,8th,16th,other:", np.round(c, 3), "b", round(b, 3))
for th in (0.4, 0.5, 0.6, 0.7):
    s = pred >= th; print("p(ghost)>=", th, "flagged", int(s.sum()), "ghost precision", round(y[s].mean(), 3), "recall", round(s[y].mean(), 3))
json.dump(dict(g0=b, g_r=float(c[0]), g_p=float(c[1]), g_pos=[0.0, float(c[2]), float(c[3]), float(c[4])]), open(OUT / "ghost_fit.json", "w"))
