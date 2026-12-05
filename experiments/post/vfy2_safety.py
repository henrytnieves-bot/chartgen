"""Stage safety: determinism, idempotence, degenerate input, post_crash invariants (synthetic + real val songs)."""
import sys, os, copy
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
from chartgen import post_crash as PC, post_toms as PT, infer
from chartgen.labels import Pad, PAD_LANE
from chartgen.post import Ctx, PNote, sort_notes
from chartgen.tempo import Grid, RES
import chartgen.post_snare, chartgen.post_streams, chartgen.post_play
def mkctx(T, rng, scale=1.0):
    P = (rng.random((T, 8)) ** 3 * scale).astype(np.float32).clip(0, 0.999)
    grid = Grid(np.arange(0, T / 100 / 0.5 + 8) * 0.5, [], [])
    return Ctx(probs=P, feats=np.zeros((T, 84), np.float32), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=np.full(8, 0.5, np.float32))
def key(ns): return [(n.tick, n.time, int(n.pad), n.prob, n.dyn) for n in ns]
def inv(ns):
    by = {}
    for n in ns: by.setdefault(n.tick, []).append(int(n.pad))
    dup = sum(len(v) != len(set(v)) for v in by.values())
    lane = sum(len({PAD_LANE[Pad(p)] for p in v}) != len(v) for v in by.values())
    return dup, lane, max((sum(p != 0 for p in v) for v in by.values()), default=0)
rng = np.random.default_rng(0)
out = {}
for name, mk in {"empty": lambda: [], "one": lambda: [PNote(96, 0.5, Pad.SNARE, 0.9)],
                 "one_tom": lambda: [PNote(96, 0.5, Pad.Y_TOM, 0.9)],
                 "2000_one_region": lambda: sort_notes([PNote(int(t), t / 192 * 0.5, Pad(int(p)), float(rng.random())) for t, p in
                       {(int(rng.integers(0, 400)), int(rng.integers(0, 8))) for _ in range(2000)}]),
                 "2000_same_tick": lambda: [PNote(100, 0.26, Pad(p), 0.6 + 0.01 * p) for p in range(8)] * 1}.items():
    notes = mk(); ctx = mkctx(3000, rng, 1.0 if name != "empty" else 1.0)
    for mod in (PC, PT):
        try:
            a = mod.apply(list(notes), ctx); b = mod.apply(list(notes), ctx); c = mod.apply(list(a), ctx)
            out[(name, mod.__name__)] = dict(n_in=len(notes), n_out=len(a), det=key(a) == key(b), idem=key(a) == key(c), inv=inv(a), sorted=key(a) == key(sort_notes(a)),
                                              added=len({(n.tick, int(n.pad)) for n in a} - {(n.tick, int(n.pad)) for n in notes}))
        except Exception as e:
            out[(name, mod.__name__)] = f"EXC {type(e).__name__}: {e}"
    # full chain
    try:
        r, st = infer.postprocess(list(notes), ctx, log=lambda *_: None); out[(name, "chain")] = dict(n_out=len(r), skipped=[k for k, v in st.items() if "skipped" in v])
    except Exception as e: out[(name, "chain")] = f"EXC {e}"
# ctx without probs / zero-length probs
ctx0 = mkctx(10, rng); ctx0.probs = np.zeros((0, 8), np.float32)
out[("zero-len probs", "crash")] = len(PC.apply([PNote(96, 0.5, Pad.SNARE, 0.9)], ctx0))
for k, v in out.items(): print(k, v)
# real val songs: invariants of post_crash additions, determinism, idempotence
import streams_lib as L
from common import Corpus
from chartgen.events import decode
from chartgen.tempo import quantize
c = Corpus(); th = L.thresholds("B"); holder = {}
bad = dict(lane=0, ride_on_crash_added=0, dup=0, nonidem_crash=0, nonidem_toms=0, nondet=0, hands3=0, songs=0, added=0, crash_after_ride_tick=0, toms_added=0, toms_gt2=0)
for s in c.val:
    h = L.load_human(s["md5"], c.ref(s), s["len"])
    if h is None: continue
    probs = L.probs_for("B", s["md5"], lambda: c.song_feats(s), holder); grid = L.chart_grid(h)
    ctx = Ctx(probs=probs, feats=c.song_feats(s), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
    ev = decode(probs, th); base = infer.model_pnotes(ev, quantize(ev.times, ev.pads, grid), ctx); bad["songs"] += 1
    a = PC.apply(list(base), ctx); a2 = PC.apply(list(base), ctx); a3 = PC.apply(list(a), ctx)
    bad["nondet"] += key(a) != key(a2); bad["nonidem_crash"] += key(a) != key(a3)
    have = {(n.tick, int(n.pad)) for n in base}; new = [n for n in a if (n.tick, int(n.pad)) not in have]; bad["added"] += len(new)
    by0 = {}
    for n in base: by0.setdefault(n.tick, set()).add(int(n.pad))
    for n in new:
        here = by0.get(n.tick, set())
        if any(PAD_LANE[Pad(q)] == PAD_LANE[n.pad] for q in here): bad["lane"] += 1
        if int(n.pad) == 5 and 7 in here: bad["ride_on_crash_added"] += 1
        if int(n.pad) == 7 and 5 in here: bad["crash_after_ride_tick"] += 1
        if len(here - {0}) >= 2: bad["hands3"] += 1
    d, l, mx = inv(a); bad["dup"] += d; bad["lane"] += 0
    t = PT.apply(list(base), ctx); t3 = PT.apply(list(t), ctx); bad["nonidem_toms"] += key(t) != key(t3)
    bad["toms_added"] += len({(n.tick, int(n.pad)) for n in t} - have)
    by = {}
    for n in t:
        if int(n.pad) in (2, 4, 6): by[n.tick] = by.get(n.tick, 0) + 1
    bad["toms_gt2"] += sum(v > 2 for v in by.values())
print("REAL VAL B", bad)
