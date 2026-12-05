"""Step 1 (feasibility, report-only): are crashes that checkpoint B charts as NO cymbal separable, from the drum-stem spectrogram alone,
from other hits (kick/snare without cymbal, hi-hat, ride)?  ENST sep + MDB sep with true instrument labels.  Nothing here tunes the shipped rule.
usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big uv run python experiments/post/rescue_feas.py [--c1]  -> /Volumes/maxone/chartgen/post/rescue/feas*.{json,npz}"""
import sys, json, argparse, warnings
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "src")
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from common import decode_fast
import mdb, enst
from ipilot_common import p_any
from chartgen import rescue_feats as RF
warnings.filterwarnings("ignore")
OUT = "/Volumes/maxone/chartgen/post/rescue/"
ap = argparse.ArgumentParser(); ap.add_argument("--c1", action="store_true", help="count ENST c1 (drummer 1 time-keeping crash) as crash"); a = ap.parse_args()
J = json.load(open("/Volumes/maxone/chartgen/instruments/ifull/eval_full_s0.json")); TH = np.array(J["thresholds"], np.float32)
PR = np.load("/Volumes/maxone/chartgen/instruments/ifull/probs_full_s0.npz")
def merge_tom(P): P = P.copy(); P[:, 4] = p_any(P, 4, 6); P[:, 6] = 0; return P
GRP = {"crash": "crash", "kick": "ks", "snare": "ks", "hihat": "hat", "ride": "ride"}
ENST_CRASH = {"cr1", "cr2", "cr5", "ch1", "ch5", "spl2"} | ({"c1"} if a.c1 else set())
CYMLAB = {"CHH", "OHH", "RDC", "RDB", "CRC", "CHC", "SPC", "PHH", "TMB"} | {"chh", "ohh", "rc2", "rc3", "rc4", "c1", "cr1", "cr2", "cr5", "ch1", "ch5", "spl2", "c4", "c4#ride", "c1#ride", "cb"}
def klass(src, lab):
    if src == "mdb":
        m = mdb.REQ.get(lab)
        return {"kick": "ks", "snare": "ks", "hihat": "hat", "ride": "ride", "crash": "crash"}.get(m)
    if lab in ENST_CRASH: return "crash"
    m = enst.REQ.get(lab)
    return {"kick": "ks", "snare": "ks", "hihat": "hat", "ride": "ride"}.get(m)

rows = []  # dict per labelled hit
for src, trs in (("mdb", mdb.tracks("sep")), ("enst", enst.tracks("sep"))):
    for t in trs:
        F = t.feats; fl = RF.hi_flux(F); hi = RF.high_band(F); base = RF.floor_of(hi)
        on = RF.onsets(F, flux=fl)
        Xon = RF.feats_at(F, on, hi, base)
        key = ("mdb_sep/" if src == "mdb" else "enst_sep/") + t.name
        ev = decode_fast(merge_tom(PR[key].astype(np.float32)), TH)
        ct = np.sort(np.asarray(ev.times)[np.isin(ev.pads, [3, 5, 7])])
        pads = np.asarray(ev.pads); et = np.asarray(ev.times)
        lab = [str(x) for x in t.labels]; tm = np.asarray(t.times, float)
        lab_ok = [i for i, l in enumerate(lab) if not l.endswith("#ride")]
        cym_t = np.sort(np.array([tm[i] for i in lab_ok if lab[i] in CYMLAB]))
        frames, meta = [], []
        for i in lab_ok:
            k = klass(src, lab[i])
            if k is None: continue
            f0 = int(round(tm[i] * 100)); lo, hi_ = max(0, f0 - 3), min(len(fl), f0 + 4)
            if hi_ <= lo: continue
            f = lo + int(np.argmax(fl[lo:hi_]))
            if k == "ks":  # kick / snare with no cymbal label within 100 ms
                if len(cym_t) and np.abs(cym_t - tm[i]).min() <= 0.10: continue
            d = np.abs(ct - tm[i]).min() if len(ct) else 9.0
            kk = np.array([abs(pads[j] - 0) for j in range(0)])
            pk = [int(p) for p, tt in zip(pads, et) if abs(tt - tm[i]) <= 0.05 and p in (3, 5, 7)]
            ksb = ((np.abs(tm - tm[i]) <= 0.03) & np.array([klass(src, l) == "ks" for l in lab])).any() if k != "ks" else True
            frames.append(f); meta.append((k, int(d > 0.05), (3 in pk, 5 in pk, 7 in pk), bool(ksb), lab[i], float(tm[i])))
        if not frames: continue
        X = RF.feats_at(F, np.array(frames), hi, base)
        # track-relative rank of the value among this track's own spectral onsets
        R = np.stack([np.searchsorted(np.sort(Xon[:, j]), X[:, j]) / max(1, len(Xon)) for j in range(X.shape[1])], 1)
        for x, r, m in zip(X, R, meta):
            rows.append(dict(src=src, track=t.name, k=m[0], missed=m[1], pk=m[2], coincide=m[3], lab=m[4], t=m[5], x=x, r=r))
print("labelled hits", len(rows))
K = np.array([r["k"] for r in rows]); MS = np.array([r["missed"] for r in rows]); TR = np.array([r["src"] + "/" + r["track"] for r in rows])
X = np.stack([r["x"] for r in rows]); R = np.stack([r["r"] for r in rows]); SRC = np.array([r["src"] for r in rows])
names = RF.NAMES
res = {"counts": {}, "auc": {}, "median": {}}
def cnt(m): return int(m.sum())
for s in ("mdb", "enst", "all"):
    ms = np.ones(len(K), bool) if s == "all" else SRC == s
    res["counts"][s] = {"crash_all": cnt(ms & (K == "crash")), "crash_missed_by_B": cnt(ms & (K == "crash") & (MS == 1)),
                        "kick_snare_no_cymbal_label": cnt(ms & (K == "ks")), "hat": cnt(ms & (K == "hat")), "hat_missed": cnt(ms & (K == "hat") & (MS == 1)),
                        "ride": cnt(ms & (K == "ride")), "ride_missed": cnt(ms & (K == "ride") & (MS == 1))}
print(json.dumps(res["counts"], indent=1))
def auc(pos, neg, M):
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]; v = np.r_[M[pos], M[neg]]
    return float(roc_auc_score(y, v)) if len(pos) and len(neg) else float("nan")
posm = np.flatnonzero((K == "crash") & (MS == 1))
negs = {"kick/snare (no cymbal label)": np.flatnonzero(K == "ks"), "hi-hat (all)": np.flatnonzero(K == "hat"), "hi-hat missed by B": np.flatnonzero((K == "hat") & (MS == 1)),
        "ride (all)": np.flatnonzero(K == "ride"), "ride missed by B": np.flatnonzero((K == "ride") & (MS == 1)), "caught crash (B charts a cymbal)": np.flatnonzero((K == "crash") & (MS == 0))}
for nm, ng in negs.items():
    res["auc"][nm] = {"n_neg": int(len(ng)), "raw": {n: round(auc(posm, ng, X[:, j]), 3) for j, n in enumerate(names)}, "track_rank": {n: round(auc(posm, ng, R[:, j]), 3) for j, n in enumerate(names)}}
    print(f"\nAUC missed crash (n={len(posm)}) vs {nm} (n={len(ng)}):  raw / track-relative rank")
    print("  " + "  ".join(f"{n} {res['auc'][nm]['raw'][n]:.2f}/{res['auc'][nm]['track_rank'][n]:.2f}" for n in names))
for g in ("crash_missed", "crash_caught", "ks", "hat", "ride"):
    m = {"crash_missed": (K == "crash") & (MS == 1), "crash_caught": (K == "crash") & (MS == 0), "ks": K == "ks", "hat": K == "hat", "ride": K == "ride"}[g]
    res["median"][g] = {n: round(float(np.median(X[m, j])), 3) for j, n in enumerate(names)} | {"n": int(m.sum())}
print("\nmedians:"); [print(" ", g, v) for g, v in res["median"].items()]
# combined model, cross-validated by track
neg_pool = np.flatnonzero(np.isin(K, ["ks", "hat", "ride"]))
idx = np.r_[posm, neg_pool]; y = np.r_[np.ones(len(posm)), np.zeros(len(neg_pool))]
grp_w = {g: 1.0 / max(1, (K[neg_pool] == g).sum()) for g in ("ks", "hat", "ride")}
w = np.r_[np.full(len(posm), 1.0 / len(posm)), [grp_w[g] / 3 for g in K[neg_pool]]]  # positives and each negative group carry equal total weight
def cv(make, feat, name):
    Z = feat[idx]; g = TR[idx]; p = np.zeros(len(idx))
    for tr, te in GroupKFold(5).split(Z, y, g):
        mdl = make(); mdl.fit(Z[tr], y[tr]); p[te] = mdl.predict_proba(Z[te])[:, 1]
    out = {"auc_pooled": round(float(roc_auc_score(y, p)), 3), "auc_weighted_equal_groups": round(float(roc_auc_score(y, p, sample_weight=w)), 3)}
    for nm, ng in (("ks", "kick/snare (no cymbal label)"), ("hat", "hi-hat (all)"), ("ride", "ride (all)")):
        mk = np.isin(idx, negs[ng]) | (y == 1); out["auc_vs_" + nm] = round(float(roc_auc_score(y[mk], p[mk])), 3)
    # precision at fixed recall levels (on the pooled mix, natural proportions of this mix)
    o = np.argsort(-p); cy = np.cumsum(y[o]); out["prec_at_recall"] = {}
    for rc in (0.1, 0.25, 0.5):
        k = int(np.searchsorted(cy, rc * y.sum())) + 1; out["prec_at_recall"][str(rc)] = round(float(cy[k - 1] / k), 3)
    res.setdefault("cv", {})[name] = out; print("CV", name, out)
Xall = np.hstack([X, R])
cv(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")), X, "logistic raw 12")
cv(lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced")), Xall, "logistic raw+rank 24")
cv(lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.06, class_weight="balanced", random_state=0), Xall, "gradient boosting raw+rank 24")
res["note"] = {"c1_counted_as_crash": a.c1, "pos": "crash labels in ENST (cr1 cr2 cr5 ch1 ch5 spl2" + (" c1" if a.c1 else "; c1 and c4 excluded as ambiguous") + ") and MDB (CRC CHC SPC) with no B cymbal event within 50 ms",
               "neg_ks": "kick/snare hits with no cymbal-type label within 100 ms", "frame": "label time snapped to the strongest high-band flux frame within +-3 frames"}
json.dump(res, open(OUT + f"feas{'_c1' if a.c1 else ''}.json", "w"), indent=1)
