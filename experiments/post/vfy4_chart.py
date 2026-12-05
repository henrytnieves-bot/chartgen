"""Independent verification of the crashrun stage on human charts: own per-song scoring, added-crash precision with bootstrap over songs,
paired bootstrap of strict / merged F1.  usage: vfy4_chart.py <split>   -> /Volumes/maxone/chartgen/post/vfy4/chart_<split>.json"""
import sys, json, os
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import hyst_sim as S
import streams_lib as L
from chartgen import infer, post_crashrun as H
from chartgen.events import class_counts, micro_f1

OUT = "/Volumes/maxone/chartgen/post/vfy4"; os.makedirs(OUT, exist_ok=True)
CHAIN = infer.STAGES

def variant_notes(sg, name):
    base = sg["base"]; ctx = S.ctx_of(sg)
    if name == "off": out = list(base)
    elif name == "params": out = H.apply(list(base), ctx, H.PARAMS)
    elif name == "bare": out = H.apply(list(base), ctx, H.PARAMS_BARE)
    else:
        th2 = sg["th"].copy(); th2[7] = float(name.split("_")[1]); b2 = L.model_notes(sg["P"], th2, sg["grid"]); out = list(b2); ctx = S.ctx_of(sg, th2)
    return infer.postprocess(out, ctx, CHAIN, log=lambda *_: None)[0]

def tm(ref, pad): return np.sort(ref.times[np.asarray(ref.pads) == pad])

def main(split):
    songs = S.prepare(split); names = ["off", "params", "bare", "thr_0.30", "thr_0.40"]
    ns = len(songs); cs = {n: np.zeros((ns, 8, 3), np.int64) for n in names}; cm = {n: np.zeros((ns, 8, 3), np.int64) for n in names}
    # added crash stats per song: [n_added, green, bluegreen, onhumanhat, rep_hat, rep_ride]
    ad = {n: np.zeros((ns, 4), np.int64) for n in names}
    for i, sg in enumerate(songs):
        off = None
        for n in names:
            out = variant_notes(sg, n)
            if n == "off": off = out
            e = L.notes_to_events(out); ref = sg["ref"]
            cs[n][i] = class_counts(e, ref); cm[n][i] = class_counts(S.remap(e, S.MERGE), S.remap(ref, S.MERGE))
            ko = {(x.tick, int(x.pad)) for x in off}
            add = np.array([x.time for x in out if int(x.pad) == 7 and (x.tick, 7) not in ko])
            if len(add):
                hg, hb = tm(ref, 7), tm(ref, 5)
                g = S.near(add, hg); bg = S.near(add, np.sort(np.concatenate([hg, hb])))
                ad[n][i] = [len(add), g.sum(), bg.sum(), 0]
        if i % 50 == 0: print(split, i, ns, flush=True)
    rng = np.random.default_rng(7); idx = rng.integers(0, ns, (2000, ns)); res = {"songs": ns}
    f = lambda c, ix: micro_f1(c[ix].sum(0))
    for n in names[1:]:
        r = {}
        for lab, c in (("strict", cs), ("merged", cm)):
            d0 = f(c[n], slice(None)) - f(c["off"], slice(None))
            bs = np.array([f(c[n], ix) - f(c["off"], ix) for ix in idx])
            r[lab] = [round(d0, 5), round(np.percentile(bs, 2.5), 5), round(np.percentile(bs, 97.5), 5), round(float((bs > 0).mean()), 3)]
        a = ad[n]; tot = a.sum(0); r["added"] = int(tot[0]); r["green"] = int(tot[1]); r["bluegreen"] = int(tot[2])
        for lab, k in (("prec_green", 1), ("prec_bluegreen", 2)):
            p0 = tot[k] / max(tot[0], 1)
            bs = []
            for ix in idx:
                t = a[ix].sum(0); bs.append(t[k] / t[0] if t[0] else np.nan)
            r[lab] = [round(float(p0), 3), round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)]
        r["notes_per_song"] = round(float((sum(cs[n][:, :, 2].sum() * 0 for _ in [0]) + 0)), 3)
        res[n] = r
    # crash class counts
    for n in names:
        res[n + "_crash_counts"] = cs[n][:, 7].sum(0).tolist(); res[n + "_f1"] = [round(micro_f1(cs[n].sum(0)), 5), round(micro_f1(cm[n].sum(0)), 5)]
    json.dump(res, open(f"{OUT}/chart_{split}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])
