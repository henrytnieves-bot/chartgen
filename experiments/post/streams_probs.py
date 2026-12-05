"""Fill the shared probability cache for tune_small, holdout_small and val (A and B). Usage: streams_probs.py A|B"""
import sys, time
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import streams_lib as L
import kit
from common import Corpus
which = sys.argv[1]
c = Corpus(); d = {s["md5"]: s for s in c.songs}
sets = [s.md5 for s in kit.songs("tune_small")] + [s.md5 for s in kit.songs("holdout_small")] + [s["md5"] for s in c.val]
holder = {}
t0 = time.time()
for i, m in enumerate(sets):
    s = d[m]
    L.probs_for(which, m, lambda: c.song_feats(s), holder)
    if i % 20 == 0:
        print(which, i, len(sets), round(time.time() - t0), flush=True)
print("done", which, flush=True)
