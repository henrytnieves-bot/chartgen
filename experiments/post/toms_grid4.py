"""Grid 4: logit gap g, tie (logit), prefer-low tie-break; per-song bootstrap CI of the tom-F1(merged) and overall-F1 deltas. tune_small."""
import json, numpy as np
import toms_eval as E, toms_lib as L
from toms_grid3 import make
from chartgen.events import prf
rng = np.random.default_rng(0)
def per_song(key, stage):
    out = []
    for notes, ctx, ref in E.items(key, "tune_small"):
        o = stage(list(notes), ctx); cs, cm = L.score(o, ctx, ref); t, s = E.stack_share(o)
        out.append((cs, cm, t, s))
    return out
def agg(rows, idx):
    cs = sum(r[0][idx] for r in rows); cm = sum(r[1][idx] for r in rows)
    return cs, cm
def metrics(rows):
    cs = sum(r[0] for r in rows); cm = sum(r[1] for r in rows)
    tom = lambda c: prf(*c[[2, 4, 6]].sum(0))[2]; f = lambda c: prf(*c.sum(0))[2]
    return dict(f1=f(cs), f1m=f(cm), tomf1=tom(cs), tomf1m=tom(cm))
def boot(base, new, n=300):
    N = len(base); d = {k: [] for k in ("f1", "f1m", "tomf1", "tomf1m")}
    for _ in range(n):
        ix = rng.integers(0, N, N)
        a = metrics([(base[i][0], base[i][1]) for i in ix]); b = metrics([(new[i][0], new[i][1]) for i in ix])
        for k in d: d[k].append(b[k] - a[k])
    return {k: (round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)) for k, v in d.items()}
if __name__ == "__main__":
    base = {k: per_song(k, lambda n, c: n) for k in "AB"}
    res = []
    for g in (0.5, 0.75, 1.0):
        for tie in (g, 1.0, 1.5, 2.0, 3.0):
            if tie < g: continue
            row = dict(g=g, tie=tie)
            for k in "AB":
                new = per_song(k, make(g, "logit", 0.0, tie / 5, True))  # make() multiplies tie by 5 in logit mode
                tn = sum(r[2] for r in new); sk = sum(r[3] for r in new)
                row[k] = dict(share=sk / tn, **{a: round(b, 4) for a, b in metrics(new).items()}, delta_ci=boot(base[k], new))
            res.append(row)
            print(f"g {g} tie {tie} |", " | ".join(f"{k}: sh {row[k]['share']:.3f} dTomF1m {row[k]['delta_ci']['tomf1m']} dTomF1 {row[k]['delta_ci']['tomf1']} dF1 {row[k]['delta_ci']['f1']}" for k in "AB"), flush=True)
    json.dump(res, open(L.OUT / "grid4.json", "w"), indent=1)
