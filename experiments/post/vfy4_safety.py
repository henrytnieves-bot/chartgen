"""Stage safety (own checks) on synthetic degenerate input and real saved-probability songs (val + holdout_small), and the Hook test song."""
import sys, json
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
import hyst_sim as S, hyst_songs as HS
from chartgen import infer, post_crashrun as H
from chartgen.labels import Pad, PAD_LANE
from chartgen.post import Ctx, PNote, sort_notes
from chartgen.tempo import Grid
key = lambda ns: [(n.tick, round(n.time, 9), int(n.pad), n.prob, n.dyn) for n in ns]
def inv(ns, base=()):
    by = {}
    for n in ns: by.setdefault(n.tick, []).append(int(n.pad))
    b0 = {}
    for n in base: b0.setdefault(n.tick, []).append(int(n.pad))
    dup = sum(len(v) != len(set(v)) for v in by.values()); lane = sum(len({PAD_LANE[Pad(p)] for p in v}) != len(v) for v in by.values())
    hands3 = sum(sum(p != 0 for p in v) > 2 for v in by.values())
    ridecrash = sum(5 in v and 7 in v for v in by.values())
    return dict(dup=dup, lane=lane, hands3=hands3, ride_with_crash=ridecrash,
                new_dup=dup - sum(len(v) != len(set(v)) for v in b0.values()), new_lane=lane - sum(len({PAD_LANE[Pad(p)] for p in v}) != len(v) for v in b0.values()),
                new_hands3=hands3 - sum(sum(p != 0 for p in v) > 2 for v in b0.values()), new_ridecrash=ridecrash - sum(5 in v and 7 in v for v in b0.values()))
def mingap(ns):
    t = np.sort([n.time for n in ns if int(n.pad) == 7]); return float(np.diff(t).min()) if len(t) > 1 else 9.
def mmss(t): return f"{int(t // 60)}:{t % 60:05.2f}"
rng = np.random.default_rng(0)
def mkctx(T, scale=1.0):
    P = (rng.random((T, 8)) ** 2 * scale).astype(np.float32).clip(0, .999)
    return Ctx(probs=P, feats=None, drums_mono=np.zeros(1, np.float32), grid=Grid(np.arange(0, T / 100 / 0.5 + 8) * 0.5, [], []), thresholds=np.full(8, .5, np.float32))
print("== synthetic")
cases = {"empty": [], "one_snare": [PNote(96, 0.5, Pad.SNARE, .9)], "one_crash": [PNote(96, 0.5, Pad.G_CYM, .9)],
         "dense_2000": sort_notes([PNote(int(t), t / 384, Pad(int(p)), float(rng.random())) for t, p in {(int(rng.integers(0, 400)), int(rng.integers(0, 8))) for _ in range(2000)}]),
         "same_tick_all_pads": [PNote(100, .26, Pad(p), .6) for p in range(8)]}
for nm, notes in cases.items():
    ctx = mkctx(3000)
    for pn, P in (("PARAMS", H.PARAMS), ("BARE", H.PARAMS_BARE)):
        try:
            a = H.apply(list(notes), ctx, P); b = H.apply(list(notes), ctx, P); c = H.apply(list(a), ctx, P)
            print(nm, pn, "n", len(notes), "->", len(a), "det", key(a) == key(b), "idem", key(a) == key(c), "sorted", key(a) == key(sort_notes(a)), inv(a, notes))
        except Exception as e: print(nm, pn, "EXC", type(e).__name__, e)
ctx = mkctx(10); ctx.probs = np.zeros((0, 8), np.float32); print("zero-len probs", len(H.apply([PNote(96, .5, Pad.SNARE, .9)], ctx)))
ctx.probs = None; print("probs None", len(H.apply([PNote(96, .5, Pad.SNARE, .9)], ctx)))
# input not mutated
ctx = mkctx(3000); n0 = cases["dense_2000"]; k0 = key(n0); H.apply(n0, ctx); print("input list/notes unchanged", key(n0) == k0)

print("== real songs (saved probs, human grid)")
tot = {}
for split in ("val", "holdout_small"):
    for pn, P in (("PARAMS", H.PARAMS), ("BARE", H.PARAMS_BARE)):
        agg = dict(songs=0, nondet=0, nonidem=0, idem_extra_notes=0, unsorted=0, min_gap_viol_new=0, new_dup=0, new_lane=0, new_hands3=0, new_ridecrash=0, added=0, removed=0, exc=0, added_before_first_note=0)
        for sg in S.prepare(split):
            base = sg["base"]; ctx = S.ctx_of(sg)
            try:
                a = H.apply(list(base), ctx, P); b = H.apply(list(base), ctx, P); c = H.apply(list(a), ctx, P)
            except Exception: agg["exc"] += 1; continue
            agg["songs"] += 1; agg["nondet"] += key(a) != key(b); agg["nonidem"] += key(a) != key(c); agg["idem_extra_notes"] += len(c) - len(a)
            agg["unsorted"] += key(a) != key(sort_notes(a))
            ko = {(n.tick, int(n.pad)) for n in base}; ka = {(n.tick, int(n.pad)) for n in a}
            agg["added"] += len(ka - ko); agg["removed"] += len(ko - ka)
            i = inv(a, base)
            for k in ("new_dup", "new_lane", "new_hands3", "new_ridecrash"): agg[k] += max(i[k], 0)
            # min spacing: among crashes, pairs closer than min_gap that include a new crash
            new = sorted(n.time for n in a if int(n.pad) == 7 and (n.tick, 7) not in ko); allc = np.sort([n.time for n in a if int(n.pad) == 7])
            for t in new:
                d = np.abs(allc - t); d = d[d > 1e-9]
                agg["min_gap_viol_new"] += int(len(d) and d.min() < 0.15 - 1e-6)
        print(split, pn, agg)
print("== Hook / test songs")
for k in HS.KEY:
    P_, ctx, base = HS.song(k)
    b, _ = infer.postprocess(list(base), ctx, infer.STAGES, log=lambda *_: None)
    for pn, P in (("PARAMS", H.PARAMS), ("BARE", H.PARAMS_BARE)):
        a = H.apply(list(base), ctx, P); a2, _ = infer.postprocess(a, ctx, infer.STAGES, log=lambda *_: None)
        a_in = infer.postprocess(H.apply(list(base), ctx, P), ctx, infer.STAGES, log=lambda *_: None)[0]
        kb = {(n.tick, int(n.pad)) for n in b}; add = [n for n in a2 if int(n.pad) == 7 and (n.tick, 7) not in kb]
        rem = [n for n in b if (n.tick, int(n.pad)) not in {(m.tick, int(m.pad)) for m in a2}]
        print(HS.KEY[k], pn, "green", sum(int(n.pad) == 7 for n in b), "->", sum(int(n.pad) == 7 for n in a2), "added", [mmss(n.time) for n in add], "removed", [(mmss(n.time), Pad(n.pad).name) for n in rem],
              "before_3:00", [mmss(n.time) for n in add if n.time < 180])
        if "Hoo" in k:
            for tgt in (248.41, 249.84, 251.28, 244.11, 246.98):
                print("   target", mmss(tgt), "crash within 40ms:", any(int(n.pad) == 7 and abs(n.time - tgt) < .04 for n in a2), "| before:", any(int(n.pad) == 7 and abs(n.time - tgt) < .04 for n in b))
