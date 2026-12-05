"""Independent re-score of off / each stage / all on the 31 val songs (report-only), per-song counts + paired bootstrap over songs."""
import sys, json
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L
from common import Corpus
from chartgen import infer
from chartgen.events import decode, class_counts, micro_f1
from chartgen.post import Ctx
from chartgen.tempo import quantize

CFGS = {"off": (), "snare": ("snare",), "streams": ("streams",), "play": ("play",), "all": infer.STAGES}

def main(key):
    c = Corpus(); th = L.thresholds(key); holder = {}
    per = {k: [] for k in CFGS}; names = []
    for s in c.val:
        m = s["md5"]; h = L.load_human(m, c.ref(s), s["len"])
        if h is None: continue
        probs = L.probs_for(key, m, lambda: c.song_feats(s), holder)
        grid = L.chart_grid(h); ref = c.ref(s)
        ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
        ev = decode(probs, th); ticks = quantize(ev.times, ev.pads, grid)
        base = infer.model_pnotes(ev, ticks, ctx); names.append(m)
        for k, st in CFGS.items():
            out = infer.postprocess(list(base), ctx, st, log=print)[0] if st else base
            per[k].append(class_counts(L.notes_to_events(out), ref))
    rng = np.random.default_rng(0); n = len(names)
    tot = {k: micro_f1(sum(v)) for k, v in per.items()}
    print(key, "songs", n, {k: round(v, 5) for k, v in tot.items()})
    idx = rng.integers(0, n, (1000, n))
    for k in CFGS:
        if k == "off": continue
        d = np.array([micro_f1(sum(per[k][i] for i in r)) - micro_f1(sum(per["off"][i] for i in r)) for r in idx])
        print(key, k, "dF1 %.5f  95%% CI [%.5f, %.5f]  P(d>0)=%.3f" % (tot[k] - tot["off"], *np.percentile(d, [2.5, 97.5]), (d > 0).mean()))
if __name__ == "__main__":
    for k in sys.argv[1:] or ["B"]: main(k)
