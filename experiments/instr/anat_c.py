"""Question C: decoding alternatives. Parameters tuned ONLY on instrument-dev sep songs (strict instrument labels) -- never on MDB/ENST.
(i) current thresholds (ipilot_eval).  (ii) exclusive decode.  (iii) per-track relative colour split.
Usage: uv run python experiments/instr/anat_c.py   -> anat/c_results.json, anat/c_report.txt"""
import sys, json, collections
sys.path.insert(0, "experiments/instr")
from anat_lib import *
from common import _cand
from scipy.ndimage import maximum_filter1d
from icache import ICache
from chartgen.events import prf

ic = ICache(); instdev = ic.select(ic.dev, cond="sep")
devref = [ic.ref(s) for s in instdev]
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
lines = []
def Pr(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s, flush=True)

def cym_sites(P, Tany):
    """peaks of p_any(b,g) >= Tany: returns frames, pb, pg (max within +-2 frames)"""
    pb, pg = P[:, 5], P[:, 7]; pa = 1 - (1 - pb) * (1 - pg)
    mx = maximum_filter1d(pa, size=5, axis=0, mode="constant")
    f = np.nonzero((pa >= mx) & (pa > 0.03) & (pa >= Tany))[0]
    mb = maximum_filter1d(pb, size=5, mode="constant")[f]; mg = maximum_filter1d(pg, size=5, mode="constant")[f]
    return f, mb, mg, pa[f]

def assemble(P, th, cyc):
    """cyc: list of (frame, pad, p). other classes by standard decode (cymbals b/g removed), then conflict resolution."""
    t, c, p = _cand(merge_tom(P)); k = (p >= th[c]) & ~np.isin(c, [5, 7])
    T = list(t[k] / config.FPS); C = list(c[k]); PP = list(p[k])
    for f, pad, pr in cyc: T.append(f / config.FPS); C.append(pad); PP.append(pr)
    ev = Events(np.array(T), np.array(C, np.int8), np.array(PP, np.float32)).sorted()
    return resolve_conflicts(ev)

def dec_excl(P, th, Tany, w, T2, sites=None):
    f, mb, mg, pa = sites if sites is not None else cym_sites(P, Tany)
    cyc = []
    for i in range(len(f)):
        blue = mb[i] * w >= mg[i]
        cyc.append((f[i], 5 if blue else 7, pa[i]))
        sm, smpad = (mg[i], 7) if blue else (mb[i], 5)
        if sm >= T2: cyc.append((f[i], smpad, sm))
    return assemble(P, th, cyc)

def two_means(d):
    c = np.array([d.min(), d.max()], float)
    for _ in range(50):
        a = np.abs(d - c[0]) <= np.abs(d - c[1])
        if a.all() or (~a).all(): return None
        n = np.array([d[a].mean(), d[~a].mean()])
        if np.allclose(n, c): break
        c = n
    return a, c

def bimodal_split(d, D_min=2.0, min_frac=0.05, min_n=3):
    """returns (is_green mask, cutoff) if bimodal per the stated criterion else None.
    criterion: 2-means split; Ashman D = sqrt2*|mu1-mu2|/sqrt(s1^2+s2^2) >= 2; each cluster >= 5% of hits and >= 3 hits; n_hits >= 8"""
    if len(d) < 8: return None
    r = two_means(d)
    if r is None: return None
    a, c = r
    lo, hi = d[a], d[~a]
    if min(len(lo), len(hi)) < max(min_n, min_frac * len(d)): return None
    s = np.sqrt(lo.var() + hi.var())
    if s == 0 or np.sqrt(2) * abs(c[0] - c[1]) / s < D_min: return None
    cut = c.mean()
    return d > cut, cut

def dec_rel(P, th, Tany, w, sites=None, stats=None):
    f, mb, mg, pa = sites if sites is not None else cym_sites(P, Tany)
    d = lg(mg) - lg(mb)
    bm = bimodal_split(d) if len(f) else None
    if stats is not None: stats["tracks"] += 1; stats["bimodal"] += bm is not None
    green = bm[0] if bm is not None else (mb * w < mg)
    cyc = [(f[i], 7 if green[i] else 5, pa[i]) for i in range(len(f))]
    return assemble(P, th, cyc)

def cls_counts(pairs_events, refs):
    """micro counts for pads 5 / 7: [tp, est, ref] each; events vs Events refs"""
    out = {5: np.zeros(3, int), 7: np.zeros(3, int)}
    for ev, ref in zip(pairs_events, refs):
        for c in (5, 7):
            e = np.sort(np.asarray(ev.times)[np.asarray(ev.pads) == c]); r = ref.times[ref.pads == c]
            out[c] += (match_count(e, r), len(e), len(r))
    return out

def f1_56(cnt): return prf(*(cnt[5] + cnt[7]))[2]

R = {}
for V in VARS:
    probs = load_probs(V); th = thr(V); Tany = th_cym_any(V)
    Pdev = [probs[f"dev/{s['md5']}"] for s in instdev]
    sitesdev = [cym_sites(p, Tany) for p in Pdev]
    # tune w, T2 on instdev (strict instrument labels), objective micro-F1 of b_cym+g_cym
    best = (-1, None)
    grid = {}
    for w in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0):
        for T2 in (0.5, 0.65, 0.8, 0.9, 0.95):
            evs = [dec_excl(p, th, Tany, w, T2, st) for p, st in zip(Pdev, sitesdev)]
            f = f1_56(cls_counts(evs, devref)); grid[(w, T2)] = f
            if f > best[0]: best = (f, (w, T2))
    w, T2 = best[1]
    Pr(f"\n#### {V}: Tany={Tany:.2f} (th_cym_any from eval json), tuned on instdev: w={w} T2={T2} instdev cym F1 {best[0]:.4f}  (i) current instdev cym F1 {f1_56(cls_counts([dec(p, th) for p in Pdev], devref)):.4f}")
    res = {"Tany": Tany, "w": w, "T2": T2, "instdev_F1_excl": best[0], "tune_grid": {f"{a}_{b}": v for (a, b), v in grid.items()}}
    for kind, subsets in (("enst", ("all", "real")), ("mdb", ("all",)), ("dev", ("all",))):
        if kind == "dev":
            trs = None
        else:
            trs = light_tracks(kind)
        for name, fn in (("i_current", lambda P, st: dec(P, th)), ("ii_exclusive", lambda P, st: dec_excl(P, th, Tany, w, T2)),
                         ("iii_relative", lambda P, st: dec_rel(P, th, Tany, w, stats=st))):
            st = collections.Counter()
            if kind == "dev":
                evs = [fn(p, st) for p in Pdev]
                for src in ("egmd", "star"):
                    idx = [i for i, s in enumerate(instdev) if s["source"] == src]
                    M = np.zeros((3, 4), int)
                    for i in idx:
                        e = evs[i]; ct, cp = cym_events(e); t_, p_, f_ = ic.ref_fine(instdev[i])
                        for tt, pp in zip(t_, p_):
                            if pp in (3, 5, 7): M[CYM[int(pp)], match_col(ct, cp, float(tt))] += 1
                    cnt = cls_counts([evs[i] for i in idx], [devref[i] for i in idx])
                    res[f"dev_{src}/{name}"] = {"conf": M.tolist(), "ride_tp_est_ref": cnt[5].tolist(), "crash_tp_est_ref": cnt[7].tolist(), **dict(st)}
                    Pr(f"  dev_{src:5s} {name:13s} conf {M.tolist()} blue tp/est/ref {cnt[5].tolist()} green tp/est/ref {cnt[7].tolist()} {dict(st)}")
                continue
            evd = {tr["name"]: fn(probs[f"{kind}/{tr['name']}"], st) for tr in trs}
            for sub in subsets:
                sel = [tr for tr in trs if sub == "all" or tr["real"]]
                M = cym_conf_events(kind, sel, evd)
                # blue/green precision via per-class matching against required labels
                cnt = {5: np.zeros(3, int), 7: np.zeros(3, int)}
                for tr in sel:
                    for pad, cl in ((5, "ride"), (7, "crash")):
                        e = np.sort(np.asarray(evd[tr["name"]].times)[np.asarray(evd[tr["name"]].pads) == pad])
                        r = np.sort(tr["times"][[cls_of(kind, l) == cl for l in tr["labels"]]])
                        cnt[pad] += (match_count(e, r), len(e), len(r))
                key = f"{kind}_{sub}/{name}"
                res[key] = {"conf": M.tolist(), "blue_tp_est_ref": cnt[5].tolist(), "green_tp_est_ref": cnt[7].tolist(), **dict(st)}
                Pr(f"  {kind}_{sub:4s} {name:13s} conf {M.tolist()} blue tp/est/ref {cnt[5].tolist()} green tp/est/ref {cnt[7].tolist()} {dict(st) if sub=='all' else ''}")
    R[V] = res
json.dump(R, open(A / "c_results.json", "w"), indent=1, default=float)
open(A / "c_report.txt", "w").write("\n".join(lines))
