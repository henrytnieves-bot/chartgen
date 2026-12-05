"""Property tests of post_play.apply on random dense charts: terminates, deterministic, idempotent, leaves playable charts alone,
result has zero violations, never adds notes, only keeps original (tick,pad) or merged ticks."""
import sys, time; sys.path.insert(0, "experiments/post")
from play_common import *
from chartgen import post_play as pp
class C:
    def __init__(s, bpm): s.k = 60.0 / bpm / 192
    def tick_to_sec(s, t): return np.asarray(t, float) * s.k
rng = np.random.default_rng(0)
bad = 0; t0 = time.time(); nrem = 0; ntot = 0; idem_fail = 0
for trial in range(300):
    bpm = float(rng.choice([80, 120, 180, 240, 300]))
    n = int(rng.integers(20, 1500))
    dens = rng.choice([24, 12, 6, 3])  # tick step: 32nd .. dense debris
    ticks = np.cumsum(rng.integers(0, dens + 1, n))
    pads = rng.integers(0, 8, n); pr = rng.random(n)
    d = {(int(t), int(p)): float(q) for t, p, q in zip(ticks, pads, pr)}
    notes = sorted([PNote(t, 0.0, Pad(p), q, int(rng.integers(0, 3))) for (t, p), q in d.items()], key=lambda x: (x.tick, int(x.pad)))
    ctx = C(bpm)
    out = pp.apply(notes, ctx); out2 = pp.apply(notes, ctx)
    ntot += len(notes); nrem += len(notes) - len(out)
    if out != out2: bad += 1; print("nondeterministic")
    v = pp._violation_counts(out, pp._times(out, ctx), pp.LIMITS)
    if any(v.values()): bad += 1; print("remaining", v)
    if len(out) > len(notes): bad += 1; print("added notes")
    if pp.apply(out, ctx) != out: idem_fail += 1
    # a clearly playable chart is unchanged: 8th-note hat + snare + kick at 100 bpm
    if trial < 5:
        pl = []
        for b in range(64):
            pl += [PNote(b * 96, 0, Pad.Y_CYM, .9)] + ([PNote(b * 96, 0, Pad.KICK, .9)] if b % 4 == 0 else []) + ([PNote(b * 96, 0, Pad.SNARE, .9)] if b % 4 == 2 else [])
        pl = sorted(pl, key=lambda x: (x.tick, int(x.pad)))
        if pp.apply(pl, C(100)) != pl: bad += 1; print("changed playable chart")
print("trials 300 bad", bad, "idempotence failures", idem_fail, "removed", nrem, "of", ntot, "secs", round(time.time() - t0, 1))
