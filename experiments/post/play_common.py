import os, sys
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt"); sys.path.insert(0, "src")
import numpy as np
from chartgen.labels import Pad
from chartgen.post import PNote, Ctx

class FakeCtx:
    """Exact-time context for human charts: tick = round(seconds*1e4)."""
    def tick_to_sec(self, tick):
        return np.asarray(tick, dtype=np.float64) / 1e4

def human_notes(s, exact=True):
    t, p = s["expert_times"], s["expert_pads"]
    o = np.lexsort((p, t))
    t, p = t[o], p[o]
    tk = np.round(t * 1e4).astype(np.int64)
    return [PNote(int(a), float(b), Pad(int(c)), 1.0) for a, b, c in zip(tk, t, p)]

def requant_human(s):
    """Human chart pushed through the generator's own beat grid + quantiser (as model output would be)."""
    from chartgen.tempo import build_grid, quantize
    t, p = s["expert_times"], s["expert_pads"]
    end = float(t[-1]) + 2.0
    grid = build_grid(np.asarray(s["beats"]), np.asarray(s["downbeats"]), end)
    tk = quantize(t, p, grid)
    seen = {}
    for a, c, b in zip(tk, p, t):
        seen.setdefault((int(a), int(c)), float(b))
    notes = [PNote(a, b, Pad(c), 1.0) for (a, c), b in seen.items()]
    ctx = Ctx(probs=np.zeros((1, 8), np.float32), feats=np.zeros((1, 84), np.float32), drums_mono=np.zeros(1, np.float32),
              grid=grid, thresholds=np.zeros(8, np.float32))
    return sorted(notes, key=lambda n: (n.tick, int(n.pad))), ctx
