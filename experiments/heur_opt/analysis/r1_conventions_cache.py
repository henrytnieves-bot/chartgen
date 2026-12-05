"""Cache base.py pre-resolve / post-resolve events and refs for a split. usage: r1_conventions_cache.py tune_small|tune"""
import sys, pickle, numpy as np
sys.path.insert(0, "experiments/heur_opt")
import kit, base
from kit import Events
split = sys.argv[1]
out = []
with kit.cpu_slots(1):
    for s in kit.songs(split):
        v = s.blind(); P = base.P
        h = base.detect(v, P)
        ev = base.kick_snare(v, h) + base.toms(v, h) + base.cymbals(v, h)
        t, pad, pr = zip(*ev)
        pre = kit.finish(t, pad, v.act, probs=pr, resolve=False)
        post = kit.finish(t, pad, v.act, probs=pr, resolve=True)
        r = s.ref
        out.append(dict(md5=s.md5, charter=s.charter, secs=s.seconds,
            pre=(pre.times, pre.pads, pre.probs), post=(post.times, post.pads, post.probs),
            ref=(r.times, r.pads), beats=np.asarray(s.chart.get("beats", [])), kick2x=np.asarray(s.chart.get("kick2x", [])) ))
        s.free()
pickle.dump(out, open(f"/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_conventions/{split}.pkl", "wb"))
print(len(out))
