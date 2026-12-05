"""Tune the stage parameters on tune_small (A and B pooled) with the closed-form F1 gain, then check with the real stage.
Usage: streams_tune.py   -> /Volumes/maxone/chartgen/post/streams/tuned.json"""
import sys, json, collections
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_lib as L
from streams_data import bundles, ctx_of
from streams_table import table
from streams_eval import evaluate, report
from chartgen import post_streams as PS
from chartgen.events import micro_f1
from chartgen.labels import Pad
from chartgen.tempo import RES

GRID = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 1.01]

def intr_rows(bs):
    rows = []
    for b in bs:
        h = b["h"]; by = collections.defaultdict(set)
        for n in b["notes"]: by[n.tick].add(int(n.pad))
        for pad in PS.CYM_PADS:
            nn = {n.tick: n for n in b["notes"] if n.pad == pad}; tk = np.array(sorted(nn))
            if len(tk) < 8: continue
            hpt = np.sort(h["times"][h["pads"] == int(pad)])
            for i, d in PS.find_intruders(tk, RES, 4):
                n = nn[int(tk[i])]
                if by[n.tick] - {int(pad), 0}: continue
                rows.append(dict(song=b["md5"], pad=int(pad), p=n.prob, has=bool(len(hpt) and np.abs(hpt - n.time).min() <= 0.05)))
    return rows

if __name__ == "__main__":
    split = "tune_small"
    data = {w: bundles(split, w) for w in "AB"}
    F0 = {w: micro_f1(evaluate(data[w], stage=lambda n, c: n)[0]) for w in "AB"}
    print("baseline micro F1", F0, {w: len(data[w]) for w in "AB"})
    f0 = float(np.mean(list(F0.values())))
    rows = [r for w in "AB" for r in table(split, w, bs=data[w])]
    best = {}
    for cell in ("free_coarse", "free_fine", "snare_coarse", "snare_fine"):
        best[cell] = []
        for per in (0, 1):
            r = [x for x in rows if x["cell"] == cell and x["period"] == per]
            res = []
            for th in GRID:
                sel = [x for x in r if x["p"] >= th]
                res.append((sum(x["has"] - f0 / 2 for x in sel), th, len(sel), sum(x["has"] for x in sel), len({x['song'] for x in sel})))
            g = max(res, key=lambda z: (z[0], z[1]))
            sel = [x for x in r if x["p"] >= g[1]]
            half = [sum(x["has"] - f0 / 2 for x in sel if (hash(x["song"]) if False else int(x["song"][:8], 16)) % 2 == k) for k in (0, 1)]
            top = max(collections.Counter(x["song"] for x in sel).values(), default=0) / max(1, len(sel))
            perw = [sum(x["has"] - f0 / 2 for x in sel if x["which"] == w) for w in "AB"]
            robust = g[4] >= 10 and min(half) > 0 and min(perw) > 0 and top <= 0.3  # >= 10 songs, both song halves gain, both checkpoints gain, no song > 30% of fills
            print(f"   robustness {cell} per={per}: songs={g[4]} halves={half[0]:.1f}/{half[1]:.1f} A/B={perw[0]:.1f}/{perw[1]:.1f} top-song share={top:.2f} -> {'keep' if robust else 'REJECT'}")
            if g[0] <= np.sqrt(max(1, g[2])) or not robust: g = (0, 1.01, 0, 0, 0)  # gain must exceed ~2 sd of its own binomial noise (sd ~ 0.5 sqrt(n)), else never fill
            print(f"{cell:13s} periodic={per} holes={len(r)} -> theta={g[1]} fills={g[2]} (tp {g[3]}, songs {g[4]}) gain={g[0]:.1f}  all-theta: " + " ".join(f"{t}:{s:.1f}" for s, t, *_ in res))
            best[cell].append(g[1])
    ir = intr_rows(data["A"]) + intr_rows(data["B"])
    drop = {}
    for pad in (3, 5):
        r = [x for x in ir if x["pad"] == pad]
        res = [(sum(f0 / 2 - x["has"] for x in r if x["p"] < th), th, sum(x["p"] < th for x in r)) for th in [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]]
        g = max(res, key=lambda z: z[0])
        if g[0] <= np.sqrt(max(1, g[2])): g = (0, 0.0, 0)
        print(f"intruder pad{pad}: n={len(r)} human_has={np.mean([x['has'] for x in r]):.2f}  drop below p={g[1]} (drops {g[2]}, gain {g[0]:.1f}) all: " + " ".join(f"{t}:{s:.1f}" for s, t, _ in res))
        drop[pad] = g[1]
    out = {"theta": {k: tuple(v) for k, v in best.items()}, "drop_intruder": drop}
    (L.OUT / "tuned.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
