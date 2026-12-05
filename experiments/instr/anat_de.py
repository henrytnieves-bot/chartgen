"""Questions D (ORACLE upper bounds, thresholds chosen on ENST itself: NOT usable as results) and E (instrument dev by fine class). CPU only.
Needs anat_ab.py first (hitrows_*.json). Usage: uv run python experiments/instr/anat_de.py -> anat/de_results.json, de_report.txt"""
import sys, json, collections
sys.path.insert(0, "experiments/instr")
from anat_lib import *
from icache import ICache
from scipy.ndimage import maximum_filter1d
from chartgen.events import prf

lines = []
def Pr(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s, flush=True)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))

def auc(pos, neg):
    """P(score_pos > score_neg) (Mann-Whitney, ties 0.5)"""
    pos, neg = np.asarray(pos), np.asarray(neg)
    if len(pos) == 0 or len(neg) == 0: return None
    s = np.concatenate([pos, neg]); r = np.empty(len(s)); o = np.argsort(s, kind="mergesort"); ss = s[o]
    ranks = np.empty(len(s)); i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]: j += 1
        ranks[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

def peaks(P, col, floor=0.03):
    x = P[:, col]; mx = maximum_filter1d(x, size=5, mode="constant"); f = np.nonzero((x >= mx) & (x > floor))[0]
    return f / config.FPS, x[f]

GRID = np.round(np.arange(0.10, 0.901, 0.05), 2)
R = {}
# ---------------- D
for kind in ("enst", "mdb"):
    trs = light_tracks(kind)
    for V in VARS:
        probs = load_probs(V); th = thr(V)
        rows = json.load(open(A / f"hitrows_{kind}_{V}.json"))
        # AUCs
        def aucs(sel):
            cr = [r for r in sel if r["cls"] == "crash"]; rd = [r for r in sel if r["cls"] == "ride"]
            d = lambda r: lg(r["pg"]) - lg(r["pb"])
            out = {}
            f_cr = [d(r) for r in cr if r["col"] in (1, 2)]; f_rd = [d(r) for r in rd if r["col"] in (1, 2)]
            out["fired_either"] = dict(auc=auc(f_cr, f_rd), n_crash=len(f_cr), n_ride=len(f_rd))
            out["all_hits"] = dict(auc=auc([d(r) for r in cr], [d(r) for r in rd]), n_crash=len(cr), n_ride=len(rd))
            # per-track z-scored (unsupervised: z over fired-either hits of the track, hit values only)
            z = []
            byt = collections.defaultdict(list)
            for r in sel:
                if r["cls"] in ("crash", "ride") and r["col"] in (1, 2): byt[r["track"]].append(r)
            zc, zr = [], []
            for t, rs in byt.items():
                v = np.array([d(r) for r in rs]); s = v.std()
                zz = (v - v.mean()) / (s if s > 0 else 1)
                for r, x in zip(rs, zz): (zc if r["cls"] == "crash" else zr).append(x)
            out["fired_either_track_zscored"] = dict(auc=auc(zc, zr), n_crash=len(zc), n_ride=len(zr))
            return out
        res = {"auc_all": aucs(rows), "auc_real": aucs([r for r in rows if r["real"]])}
        if kind == "enst":
            res["auc_by_drummer"] = {str(dm): aucs([r for r in rows if r["drummer"] == dm]) for dm in (1, 2, 3)}
            res["auc_by_crash_label_vs_all_ride"] = {}
            rd = [lg(r["pg"]) - lg(r["pb"]) for r in rows if r["cls"] == "ride" and r["col"] in (1, 2)]
            for lab in sorted({r["label"] for r in rows if r["cls"] == "crash"}):
                cv = [lg(r["pg"]) - lg(r["pb"]) for r in rows if r["label"] == lab and r["col"] in (1, 2)]
                res["auc_by_crash_label_vs_all_ride"][lab] = dict(auc=auc(cv, rd), n=len(cv))
        # oracle threshold pairs (no conflict resolution; yellow fixed at json threshold)
        names = [tr["name"] for tr in trs]; ntr = len(trs)
        ncomb = len(GRID) ** 2
        tally = np.zeros((ntr, ncomb, 3 + 3, 3), int)  # [track, combo, ref class(3) + ...]
        # tallies: conf[ref(3)][col(4)] -> 12 ; class counts blue/green tp,est,ref -> 6 ; flatten into last dim 18
        T = np.zeros((ntr, ncomb, 18), int)
        for ti, tr in enumerate(trs):
            P = probs[f"{kind}/{tr['name']}"]
            ty, py = peaks(P, 3); ky = py >= th[3]; ty = ty[ky]
            tb, pb = peaks(P, 5); tg, pg = peaks(P, 7)
            hit = [(float(t), ["hihat", "ride", "crash"].index(cls_of(kind, l))) for t, l in zip(tr["times"], tr["labels"]) if cls_of(kind, l)]
            ht = np.array([h[0] for h in hit]); hc = np.array([h[1] for h in hit])
            rt = {c: np.sort(ht[hc == c]) for c in range(3)}
            for bi, bt in enumerate(GRID):
                eb = tb[pb >= bt]
                for gi, gt in enumerate(GRID):
                    eg = tg[pg >= gt]
                    allt = np.concatenate([ty, eb, eg]); allk = np.concatenate([np.zeros(len(ty), int), np.ones(len(eb), int), np.full(len(eg), 2)])
                    o = np.argsort(allt, kind="stable"); allt, allk = allt[o], allk[o]
                    ci = bi * len(GRID) + gi
                    if len(allt) and len(ht):
                        j = np.clip(np.searchsorted(allt, ht), 1, len(allt) - 1) if len(allt) > 1 else np.zeros(len(ht), int)
                        if len(allt) > 1:
                            j = np.where(np.abs(allt[j - 1] - ht) <= np.abs(allt[j] - ht), j - 1, j)
                        ok = np.abs(allt[j] - ht) <= TOL
                        col = np.where(ok, allk[j], 3)
                    else:
                        col = np.full(len(ht), 3)
                    for c in range(3):
                        T[ti, ci, c * 4:(c + 1) * 4] = np.bincount(col[hc == c], minlength=4)
                    T[ti, ci, 12:15] = (match_count(eb, rt[1]), len(eb), len(rt[1]))
                    T[ti, ci, 15:18] = (match_count(eg, rt[2]), len(eg), len(rt[2]))
        def summarise(sel, label):
            S = T[sel].sum(0)  # [combo, 18]
            conf = S[:, :12].reshape(-1, 3, 4)
            n_ride, n_crash, n_hh = conf[0, 1].sum(), conf[0, 2].sum(), conf[0, 0].sum()
            colour = (conf[:, 1, 1] + conf[:, 2, 2]) / (n_ride + n_crash)
            f1 = lambda a: np.where(a[:, 1] > 0, 0, 0) + np.array([prf(*x)[2] for x in a])
            gF = f1(S[:, 15:18]); bF = f1(S[:, 12:15])
            def pt(ci):
                return dict(th_b=float(GRID[ci // len(GRID)]), th_g=float(GRID[ci % len(GRID)]), conf=conf[ci].tolist(), colour_acc_num=int(conf[ci, 1, 1] + conf[ci, 2, 2]),
                            den=int(n_ride + n_crash), green_tp_est_ref=S[ci, 15:18].tolist(), blue_tp_est_ref=S[ci, 12:15].tolist())
            out = {"best_colour_acc(ride->blue + crash->green over all ride+crash)": pt(int(np.argmax(colour))), "best_green_F1": pt(int(np.argmax(gF))),
                   "best_blue_F1": pt(int(np.argmax(bF)))}
            for cap in (0.02, 0.05, 0.10):
                ok = conf[:, 1, 2] <= cap * n_ride
                if ok.any():
                    cand = np.where(ok, conf[:, 2, 2], -1); out[f"max crash->green with ride->green<={int(cap*100)}% of rides"] = pt(int(np.argmax(cand)))
            # current-threshold-equivalent point
            ci = int(np.argmin(np.abs(GRID - th[5])) * len(GRID) + np.argmin(np.abs(GRID - th[7]))); out["nearest_grid_to_current_thresholds"] = pt(ci)
            return out
        sels = {"all": np.ones(ntr, bool), "real": np.array([tr["real"] for tr in trs])}
        if kind == "mdb": sels = {"all": sels["all"]}
        res["oracle"] = {k: summarise(s, k) for k, s in sels.items()}
        R[f"D/{kind}/{V}"] = res
        Pr(f"\n#### D {kind} {V} ORACLE (thresholds chosen on {kind.upper()} itself; upper bound only)")
        for k in ("auc_all", "auc_real"): Pr(" ", k, json.dumps(res[k]))
        if "auc_by_drummer" in res: Pr("  by drummer", json.dumps(res["auc_by_drummer"])); Pr("  by crash label vs rides", json.dumps(res["auc_by_crash_label_vs_all_ride"]))
        for k, v in res["oracle"].items():
            for kk, vv in v.items(): Pr(f"  oracle[{k}] {kk}: {json.dumps(vv)}")

# ---------------- E
ic = ICache(); instdev = ic.select(ic.dev, cond="sep")
for V in VARS:
    probs = load_probs(V); th = thr(V)
    rows = []
    for s in instdev:
        P = probs[f"dev/{s['md5']}"]; ev = dec(P, th); ct, cp = cym_events(ev); t_, p_, f_ = ic.ref_fine(s)
        crash_t = np.array(sorted(float(t) for t, p in zip(t_, p_) if p == 7))
        for t, p, fn in zip(t_, p_, f_):
            if p in (3, 5, 7):
                pr = frame_probs(P, float(t)); rows.append(dict(source=s["source"], fine=fn, cls={3: "hihat", 5: "ride", 7: "crash"}[int(p)], col=match_col(ct, cp, float(t)), py=float(pr[0]), pb=float(pr[1]), pg=float(pr[2])))
    res = {}
    for src in ("egmd", "star"):
        sr = [r for r in rows if r["source"] == src]
        byf = collections.defaultdict(lambda: np.zeros(4, int))
        for r in sr: byf[(r["cls"], r["fine"])][r["col"]] += 1
        res[f"{src}_by_fine_cols_yellow_blue_green_none"] = {f"{a}/{b}": v.tolist() + [int(v.sum())] for (a, b), v in sorted(byf.items())}
        d = lambda r: lg(r["pg"]) - lg(r["pb"])
        cr = [r for r in sr if r["cls"] == "crash"]; rd = [r for r in sr if r["cls"] == "ride"]
        res[f"{src}_auc_fired_either"] = dict(auc=auc([d(r) for r in cr if r["col"] in (1, 2)], [d(r) for r in rd if r["col"] in (1, 2)]),
                                             n_crash=sum(r["col"] in (1, 2) for r in cr), n_ride=sum(r["col"] in (1, 2) for r in rd))
        res[f"{src}_auc_all_hits"] = dict(auc=auc([d(r) for r in cr], [d(r) for r in rd]), n_crash=len(cr), n_ride=len(rd))
        res[f"{src}_auc_by_crash_fine_vs_all_ride_fired"] = {}
        rdf = [d(r) for r in rd if r["col"] in (1, 2)]
        for fn in sorted({r["fine"] for r in cr}):
            cv = [d(r) for r in cr if r["fine"] == fn and r["col"] in (1, 2)]
            res[f"{src}_auc_by_crash_fine_vs_all_ride_fired"][fn] = dict(auc=auc(cv, rdf), n=len(cv))
        res[f"{src}_auc_by_ride_fine_vs_all_crash_fired"] = {}
        crf = [d(r) for r in cr if r["col"] in (1, 2)]
        for fn in sorted({r["fine"] for r in rd}):
            rv = [d(r) for r in rd if r["fine"] == fn and r["col"] in (1, 2)]
            res[f"{src}_auc_by_ride_fine_vs_all_crash_fired"][fn] = dict(auc=auc(crf, rv), n=len(rv))
        bins = [0, .2, .4, .6, .8, 1.0001]
        for name, cols in (("crash_on_blue", [1]), ("crash_on_green", [2]), ("crash_none", [3])):
            H2 = np.zeros((5, 5), int)
            for r in cr:
                if r["col"] in cols: H2[np.digitize(r["pb"], bins) - 1, np.digitize(r["pg"], bins) - 1] += 1
            res[f"{src}_hist_{name}_rows_pb_cols_pg"] = H2.tolist()
        # hi-hat on blue by fine, within by_fine already
    R[f"E/{V}"] = res
    Pr(f"\n#### E instrument dev sep, model {V}")
    for k, v in res.items(): Pr(" ", k, json.dumps(v))
json.dump(R, open(A / "de_results.json", "w"), indent=1, default=float)
open(A / "de_report.txt", "w").write("\n".join(lines))
