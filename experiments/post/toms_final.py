"""Final numbers for the default post_toms rule: tune_small / holdout_small / val, A and B. -> OUT/final.json
For each split: human stacked share, model stacked share before/after, F1 strict + merged (overall and tom-only) before/after with per-song bootstrap CI,
and the same inside the full pipeline (snare, [toms], streams, play)."""
import json, sys, collections, numpy as np
import toms_lib as L
from chartgen import post_toms as PT, infer
from chartgen.events import prf
from toms_grid4 import metrics
rng = np.random.default_rng(1)
def boot(base, new, n=400):
    N = len(base); d = collections.defaultdict(list)
    for _ in range(n):
        ix = rng.integers(0, N, N); a = metrics([base[i] for i in ix]); b = metrics([new[i] for i in ix])
        for k in a: d[k].append(b[k] - a[k])
    return {k: [round(float(np.mean(v)), 4), round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] for k, v in d.items()}
def share(notes):
    by = collections.Counter(n.tick for n in notes if int(n.pad) in L.TOMS); tn = sum(by.values()); sk = sum(v for v in by.values() if v >= 2)
    return tn, sk
def hshare(split):
    c, by = L.SL.corpus(); tn = sk = sn = 0
    for m in L.md5s(split):
        s = by[m]; g = L.groups_from_arrays(s["expert_times"], s["expert_pads"])
        for t, ps in g:
            k = sum(p in L.TOMS for p in ps); tn += k; sk += k if k >= 2 else 0
    return tn, sk
res = {}
for split in ("tune_small", "holdout_small", "val"):
    htn, hsk = hshare(split); res[split] = {"human": {"tom_notes": htn, "stacked": hsk, "share": hsk / htn}}
    for key in "AB":
        rows = {"off": [], "toms": [], "pipe_no_toms": [], "pipe_toms": []}; sh = {k: [0, 0] for k in rows}; ns = 0
        for m in L.md5s(split):
            r = L.load(key, m, feats=(split != "tune_small" or True))
            if r is None: continue
            notes, ctx, ref = r; ns += 1
            outs = {"off": notes, "toms": PT.apply(list(notes), ctx)}
            for name, st in (("pipe_no_toms", ("snare", "streams", "play")), ("pipe_toms", ("snare", "toms", "streams", "play"))):
                outs[name] = infer.postprocess(list(notes), ctx, st, log=lambda *_: None)[0]
            for name, o in outs.items():
                cs, cm = L.score(o, ctx, ref); rows[name].append((cs, cm)); t, s = share(o); sh[name][0] += t; sh[name][1] += s
        res[split][key] = {"songs": ns}
        for name in rows:
            res[split][key][name] = dict(metrics(rows[name]), tom_notes=sh[name][0], stacked=sh[name][1], share=sh[name][1] / sh[name][0],
                                          notes=int(sum(r[0][:, 1].sum() for r in rows[name])))
        res[split][key]["delta_toms_vs_off"] = boot(rows["off"], rows["toms"])
        res[split][key]["delta_pipe_toms_vs_pipe"] = boot(rows["pipe_no_toms"], rows["pipe_toms"])
        print(split, key, json.dumps({k: res[split][key][k] for k in ("off", "toms", "delta_toms_vs_off", "pipe_no_toms", "pipe_toms", "delta_pipe_toms_vs_pipe")}), flush=True)
    print(split, "human", res[split]["human"], flush=True)
json.dump(res, open(L.OUT / "final.json", "w"), indent=1)
