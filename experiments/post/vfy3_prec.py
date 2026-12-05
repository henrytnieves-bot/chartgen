"""Independent precision of post_rescue added notes on human charts (own matching) + stage safety. usage: vfy3_prec.py <split>"""
import os, sys, json, copy
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
import numpy as np, streams_lib as L
from common import Corpus
from crash_data import load
from chartgen import infer, post_rescue as PR
from chartgen.labels import PAD_LANE, Pad
from chartgen.post import Ctx
from chartgen.tempo import Grid
split = sys.argv[1]
c = Corpus(); d = {s["md5"]: s for s in c.songs}; bs = load(split)
THRS = (0.24, 0.15); rows = {t: [] for t in THRS}; viol = dict(impure=0, nondet=0, notidem=0, cym_tick=0, hands=0, lane=0, spacing=0, notgreen=0, removed=0); nadd = 0
for b in bs:
    probs = b["probs"].astype(np.float32); grid = Grid(b["knots"], [], []); base = L.model_notes(probs, b["th"], grid)
    ctx = Ctx(probs=probs, feats=c.song_feats(d[b["md5"]]), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=b["th"])
    pre, _ = infer.postprocess(list(base), ctx, infer.STAGES, log=lambda *_: None)   # rescue appended AFTER chain (isolation)
    ht = np.asarray(b["htimes"], float); hp = np.asarray(b["hpads"]); hbg = np.sort(ht[np.isin(hp, [5, 7])])
    for thr in THRS:
        snap = copy.deepcopy(pre); o1 = PR.apply(pre, ctx, thr); o2 = PR.apply(pre, ctx, thr)
        viol["impure"] += snap != pre; viol["nondet"] += o1 != o2; viol["notidem"] += PR.apply(o1, ctx, thr) != o1
        bk = {(n.tick, int(n.pad)) for n in pre}; new = [n for n in o1 if (n.tick, int(n.pad)) not in bk]
        viol["removed"] += len(bk - {(n.tick, int(n.pad)) for n in o1})
        bt = {}
        for n in pre: bt.setdefault(n.tick, []).append(int(n.pad))
        by = {}
        for n in o1: by.setdefault(n.tick, []).append(int(n.pad))
        cym_pre = np.array([n.time for n in pre if int(n.pad) in (3, 5, 7)])
        # human bg notes already matched by an existing predicted cymbal within 50 ms
        matched = {int(np.argmin(np.abs(hbg - t))) for t in cym_pre if len(hbg) and np.abs(hbg - t).min() <= 0.05}
        used = set(); ok = 0
        for n in sorted(new, key=lambda n: n.time):
            if thr == 0.24:
                viol["notgreen"] += int(n.pad) != 7; viol["cym_tick"] += any(q in (3, 5, 7) for q in bt.get(n.tick, []))
                viol["hands"] += sum(q != 0 for q in by[n.tick]) > 2; viol["lane"] += len({PAD_LANE[Pad(q)] for q in by[n.tick]}) != len(by[n.tick])
                viol["spacing"] += any(abs(m.time - n.time) < PR.SPACING - 1e-9 for m in o1 if int(m.pad) == 7 and m is not n)
            hit = False
            if len(hbg):
                j = int(np.argmin(np.abs(hbg - n.time)))
                if abs(hbg[j] - n.time) <= 0.05 and j not in matched and j not in used: hit = True; used.add(j)
            ok += hit
        rows[thr].append((len(new), ok))
out = {"split": split, "songs": len(bs), "violations": viol}
for thr in THRS:
    a = np.array(rows[thr]); rng = np.random.default_rng(0); n = len(a); bsp = []
    for _ in range(2000):
        i = rng.integers(0, n, n); den = a[i, 0].sum(); bsp.append(a[i, 1].sum() / den if den else np.nan)
    out[str(thr)] = dict(added=int(a[:, 0].sum()), right=int(a[:, 1].sum()), prec=float(a[:, 1].sum() / max(1, a[:, 0].sum())), ci95=[float(x) for x in np.nanpercentile(bsp, [2.5, 97.5])], p_nan=float(np.isnan(bsp).mean()), songs_with=int((a[:, 0] > 0).sum()))
print(json.dumps(out)); json.dump(out, open(f"/Volumes/maxone/chartgen/post/rescue/vfy3_prec_{split}.json", "w"), indent=1)
