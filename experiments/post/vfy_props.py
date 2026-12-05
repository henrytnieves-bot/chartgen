"""Stage properties (determinism, idempotence, adversarial inputs) and effect of play / streams / snare on 30 human Expert charts (holdout_small, none tuned on val)."""
import sys, time, collections
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt")
import numpy as np, kit
import streams_lib as L
from common import Corpus
from chartgen import post_play, post_streams, post_snare
from chartgen.labels import Pad
from chartgen.post import Ctx, PNote, sort_notes
from chartgen.events import decode
from chartgen.tempo import quantize
from chartgen import infer
STG = {"snare": post_snare, "streams": post_streams, "play": post_play}
key = lambda ns: [(n.tick, int(n.pad), n.dyn) for n in ns]
th = L.thresholds("B"); holder = {}
c = Corpus(); by = {s["md5"]: s for s in c.songs}
songs = [by[s.md5] for s in kit.songs("holdout_small")]
tot = {k: collections.Counter() for k in STG}; used = 0; nondet = collections.Counter(); notidem = collections.Counter()
mod_idem = collections.Counter(); first_ctx = None
for s in songs:
    if used >= 30: break
    m = s["md5"]; h = L.load_human(m, c.ref(s), s["len"])
    if h is None: continue
    used += 1
    probs = L.probs_for("B", m, lambda: c.song_feats(s), holder); feats = c.song_feats(s)
    ctx = Ctx(probs=probs, feats=feats, drums_mono=np.zeros(1, np.float32), grid=L.chart_grid(h), thresholds=th)
    if first_ctx is None: first_ctx = ctx
    tk = L.human_to_192(h); pads = h["pads"]; tms = h["times"]
    seen = {}
    for a, p, t in zip(tk, pads, tms): seen.setdefault((int(a), int(p)), float(t))
    hum = sort_notes([PNote(a, t, Pad(p), ctx.prob_at(t, p)) for (a, p), t in seen.items()])
    # model output on same grid
    ev = decode(probs, th); mod = infer.model_pnotes(ev, quantize(ev.times, ev.pads, ctx.grid), ctx)
    for name, M in STG.items():
        o = M.apply(list(hum), ctx); o2 = M.apply(list(hum), ctx)
        if key(o) != key(o2): nondet[name] += 1
        kb = {(n.tick, int(n.pad)) for n in hum}; ka = {(n.tick, int(n.pad)) for n in o}
        T = tot[name]; T["notes"] += len(hum); T["removed"] += len(kb - ka); T["added"] += len(ka - kb)
        T["ghost_marked"] += sum(n.dyn == 1 for n in o)
        if (kb - ka) or (ka - kb): T["songs_touched"] += 1
        om = M.apply(list(mod), ctx)
        if key(M.apply(list(om), ctx)) != key(om): notidem[name] += 1
    full = infer.postprocess(list(mod), ctx, log=lambda *_: None)[0]
    again = post_play.apply(list(full), ctx)
    if key(again) != key(full): mod_idem["post_play_on_full_output_changed"] += 1
    pp1 = post_play.apply(list(mod), ctx)
    if key(post_play.apply(list(pp1), ctx)) != key(pp1): mod_idem["post_play_own_output_changed"] += 1
print("human songs", used)
for k, v in tot.items(): print("human", k, dict(v))
print("nondeterministic songs", dict(nondet), "non-idempotent on model output", dict(notidem), dict(mod_idem))
# adversarial
rng = np.random.default_rng(1)
ctx = first_ctx
def mk(n, ticks, pads=None):
    out = {}
    for _ in range(n):
        t = int(rng.choice(ticks)); p = int(rng.integers(0, 8)) if pads is None else int(rng.choice(pads))
        out[(t, p)] = PNote(t, float(ctx.tick_to_sec(t)), Pad(p), float(rng.random()), int(rng.integers(0, 2)))
    return sort_notes(list(out.values()))
cases = {"empty": [], "one": [PNote(192, 1.0, Pad.SNARE, 0.9)], "one_at_0": [PNote(0, 0.0, Pad.KICK, 0.9)],
         "2000_dense_region": mk(6000, np.arange(1000, 1000 + 192 * 2), None),
         "2000_one_tick": [PNote(960, 5.0, Pad(p), 0.5) for p in range(8)] * 250,
         "2000_adjacent_ticks": mk(6000, np.arange(2000, 2300), None),
         "2000_rides": mk(3000, np.arange(0, 192 * 12, 24), [3, 4, 5]), "dup_notes": [PNote(192, 1.0, Pad.SNARE, 0.9)] * 2000}
for name, M in STG.items():
    for cn, ns in cases.items():
        t0 = time.time()
        try:
            o = M.apply(list(ns), ctx); o2 = M.apply(list(ns), ctx)
            res = f"ok in={len(ns)} out={len(o)} det={key(o)==key(o2)} sorted={key(o)==key(sorted(o, key=lambda n:(n.tick,int(n.pad),)) if False else sort_notes(o))}"
        except Exception as e:
            res = f"EXC {type(e).__name__}: {e}"
        print(name, cn, res, f"{time.time()-t0:.2f}s", flush=True)
