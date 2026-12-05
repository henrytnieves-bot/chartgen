"""Independent re-score of checkpoint B on the 31 val songs, with/without the new stages; paired bootstrap over songs (1000)."""
import sys, json, os
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import streams_lib as L
from common import Corpus
from chartgen import infer
from chartgen.events import Events, decode, class_counts, micro_f1
from chartgen.post import Ctx
from chartgen.tempo import quantize
CF = {"v3": ("snare","streams","play"), "v4": ("crash","ridefix","snare","streams","toms","play"),
      "v3+crash": ("crash","ridefix","snare","streams","play"), "v3+toms": ("snare","streams","toms","play"), "none": ()}
M1={6:4}; M2={6:4,7:5}
def remap(ev, mp): return Events(np.asarray(ev.times,float), np.array([mp.get(int(x),int(x)) for x in ev.pads], np.int8))
key = sys.argv[1] if len(sys.argv)>1 else "B"
c = Corpus(); th = L.thresholds(key); holder = {}
per = {k: [] for k in CF}
for s in c.val:
    m = s["md5"]; h = L.load_human(m, c.ref(s), s["len"])
    if h is None: continue
    probs = L.probs_for(key, m, lambda: c.song_feats(s), holder); grid = L.chart_grid(h); ref = c.ref(s)
    ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=np.zeros(1,np.float32), grid=grid, thresholds=th)
    ev = decode(probs, th); ticks = quantize(ev.times, ev.pads, grid); base = infer.model_pnotes(ev, ticks, ctx)
    for k, st in CF.items():
        out,_ = infer.postprocess(list(base), ctx, st, log=lambda *_: None) if st else (base,{})
        e = L.notes_to_events(out)
        per[k].append(np.stack([class_counts(e,ref), class_counts(remap(e,M1),remap(ref,M1)), class_counts(remap(e,M2),remap(ref,M2))]))
per = {k: np.array(v) for k,v in per.items()}  # [S,3,8,3]
S = per["v4"].shape[0]; print("songs", S)
f = lambda a, j: micro_f1(a[:, j].sum(0))
rng = np.random.default_rng(0); idx = rng.integers(0, S, (1000, S))
res = {}
for new in ("v4","v3+crash","v3+toms"):
  for old in ("v3","none"):
    if new!="v4" and old!="v3": continue
    row = {}
    for j,nm in enumerate(("strict","lowtom","lowtom_bgcym")):
        d0 = f(per[new],j)-f(per[old],j)
        bs = np.array([f(per[new][i],j)-f(per[old][i],j) for i in idx])
        row[nm] = dict(old=round(f(per[old],j),5), new=round(f(per[new],j),5), delta=round(d0,5), ci=[round(np.percentile(bs,2.5),5), round(np.percentile(bs,97.5),5)], frac_pos=float((bs>0).mean()))
    res[f"{new} vs {old}"] = row
    print(new, "vs", old, json.dumps(row))
os.makedirs("/Volumes/maxone/chartgen/post/vfy2", exist_ok=True)
json.dump(res, open(f"/Volumes/maxone/chartgen/post/vfy2/val_{key}.json","w"), indent=1)
