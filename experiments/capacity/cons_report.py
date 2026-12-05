"""Tables from eval.pkl: recall on consensus vs contested, precision split, peak-probability buckets, bootstrap over songs."""
import sys, pickle, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "src")
import numpy as np
from cons_build import LEVELS, CLASS_NAMES
OUT = "/Volumes/maxone/chartgen/capacity/cons/"
D = pickle.load(open(OUT + "eval.pkl", "rb")); res, TH = D["res"], D["TH"]
units = pickle.load(open(OUT + "units.pkl", "rb"))["units"]
songs = sorted({u["song"] for u in units}); sid = {s: i for i, s in enumerate(songs)}; U2S = np.array([sid[u["song"]] for u in units]); NS = len(songs)
rng = np.random.default_rng(0); BOOT = rng.integers(0, NS, (2000, NS))
def boot(num_s, den_s):
    """num_s, den_s: per-song count arrays -> (point, lo, hi) of sum(num)/sum(den), resampling songs."""
    pt = num_s.sum() / max(1, den_s.sum()); w = np.stack([np.bincount(b, minlength=NS) for b in BOOT])
    v = (w @ num_s) / np.maximum(1, w @ den_s); return pt, *np.percentile(v, [2.5, 97.5])
def per_song(mask, extra=None):
    return np.bincount(U2S[extra[mask]] if extra is not None else mask, minlength=NS).astype(float)
def fmt(t): return f"{t[0]:.3f} [{t[1]:.3f},{t[2]:.3f}]"
PEAK_TH = {}
def bucket(peak8, cls, lv, mn):
    """0 no-signal (<0.05), 1 weak (0.05-0.2), 2 near miss (0.2..thr), 3 lost to conflict resolution (>=thr)."""
    mp = LEVELS[lv]; th = TH[mn]; out = np.zeros(len(cls), int)
    for c in sorted(set(mp.values())):
        pads = [p for p in range(8) if mp[p] == c]; sel = cls == c
        pk = peak8[sel][:, pads]; mx = pk.max(1); above = (pk >= th[pads][None]).any(1)
        out[sel] = np.where(mx < 0.05, 0, np.where(mx < 0.2, 1, np.where(above, 3, 2)))
    return out
OUTJ = {}; lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)
for lv in LEVELS:
    names = CLASS_NAMES[lv]; P(f"\n================ LEVEL {lv} ================")
    for mn in "ABS":
        R = res[mn][lv]; co, ct, ev = R["cons"], R["cont"], R["ev"]
        P(f"\n--- model {mn} ({lv}) ---")
        P(f"{'class':8s} {'n_cons':>7s} {'recall_cons [95% song-boot]':>30s} {'n_cont':>7s} {'recall_cont':>30s} | {'n_model':>7s} {'prec->cons':>8s} {'->contested only':>16s} {'->neither':>9s}")
        rows = list(range(len(names))) + [None]
        for c in rows:
            sc = np.ones(len(co["cls"]), bool) if c is None else co["cls"] == c; st = np.ones(len(ct["cls"]), bool) if c is None else ct["cls"] == c
            se = np.ones(len(ev["cls"]), bool) if c is None else ev["cls"] == c
            r1 = boot(per_song(sc & co["found"], co["unit"]), per_song(sc, co["unit"])); r2 = boot(per_song(st & ct["found"], ct["unit"]), per_song(st, ct["unit"]))
            ne = per_song(se, ev["unit"]); s0 = boot(per_song(se & (ev["cat"] == 0), ev["unit"]), ne); s1 = boot(per_song(se & (ev["cat"] == 1), ev["unit"]), ne); s2 = boot(per_song(se & (ev["cat"] == 2), ev["unit"]), ne)
            nm = "ALL" if c is None else names[c]
            P(f"{nm:8s} {sc.sum():7d} {fmt(r1):>30s} {st.sum():7d} {fmt(r2):>30s} | {int(ne.sum()):7d} {s0[0]:8.3f} {s1[0]:16.3f} {fmt(s2):>9s}")
            OUTJ[f"{lv}/{mn}/{nm}"] = dict(n_cons=int(sc.sum()), recall_cons=r1, n_cont=int(st.sum()), recall_cont=r2, n_model=int(ne.sum()), prec_cons=s0[0], prec_contested_only=s1[0], prec_neither=s2)
        # peak buckets of missed consensus notes
        miss = ~co["found"]; bk = bucket(co["peak8"], co["cls"], lv, mn)
        P(f"missed consensus notes by model peak prob (+-3 frames, acceptable pads): per class counts [no-signal<0.05 | weak 0.05-0.2 | near 0.2..thr | lost-to-conflict]; misses per 1000 consensus")
        for c in rows:
            sc = np.ones(len(co["cls"]), bool) if c is None else co["cls"] == c; m = sc & miss; nm = "ALL" if c is None else names[c]
            cnt = [int((m & (bk == b)).sum()) for b in range(4)]; n = int(sc.sum())
            P(f"{nm:8s} n_cons={n:6d} missed={int(m.sum()):6d} ({1000 * m.sum() / max(1, n):6.1f}/1000)  buckets={cnt}  per1000=[{', '.join(f'{1000 * x / max(1, n):.1f}' for x in cnt)}]  nosig_share_of_miss={cnt[0] / max(1, m.sum()):.2f} nosig+weak={((cnt[0] + cnt[1]) / max(1, m.sum())):.2f} near_share={cnt[2] / max(1, m.sum()):.2f} conflict_share={cnt[3] / max(1, m.sum()):.2f}")
            OUTJ[f"{lv}/{mn}/{nm}/miss"] = dict(n_cons=n, missed=int(m.sum()), buckets=cnt)
open(OUT + "report.txt", "w").write("\n".join(lines)); json.dump(OUTJ, open(OUT + "report.json", "w"), default=float)
