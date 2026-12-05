"""Violations per 1000 notes before/after post_play, notes removed, F1 before/after, for checkpoint A/B on a split.
usage: play_eval.py <A|B> <tune_small|holdout_small|val> [--set k=v ...]   (grid = built from the human chart's own beats:
the audio beat tracker is not run here, so tempo-tracking errors are not part of this measurement)"""
import sys, json, time; sys.path.insert(0, "experiments/post")
from play_common import *
from pathlib import Path
import torch
import kit
from common import Corpus
from chartgen import post_play as pp, config
from chartgen.events import decode, Events, class_counts, micro_f1, playability_violations
from chartgen.tempo import build_grid, quantize
from chartgen.post import Ctx, sort_notes

CK = {"A": "/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt",
      "B": "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt"}
ROOT = Path("/Volumes/maxone/chartgen/post/probs")

def model_notes(probs, th, s):
    ev = decode(probs, th)
    end = len(probs) / config.FPS
    grid = build_grid(np.asarray(s["beats"]), np.asarray(s["downbeats"]), end)
    ctx = Ctx(probs=probs, feats=np.zeros((1, 84), np.float32), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
    ticks = quantize(ev.times, ev.pads, grid)
    d = {}
    for t, p, tm in zip(ticks, ev.pads, ev.times):
        d.setdefault((int(t), int(p)), float(tm))
    ct = {k[0] for k in d if k[1] == int(Pad.G_CYM)}
    notes = [PNote(t, tm, Pad(p), ctx.prob_at(tm, p)) for (t, p), tm in d.items() if not (p == int(Pad.B_CYM) and t in ct)]
    return sort_notes(notes), ctx

def to_events(notes, ctx):
    t = ctx.tick_to_sec(np.array([n.tick for n in notes])) if notes else np.zeros(0)
    return Events(np.asarray(t, float), np.array([int(n.pad) for n in notes], np.int8)).sorted()

def run(key, split, limits=None, verbose=True):
    c = Corpus(); by = {s["md5"]: s for s in c.songs}
    songs = [by[s.md5] for s in kit.songs(split)] if split != "val" else c.val
    th = np.asarray(torch.load(CK[key], map_location="cpu", weights_only=False)["thresholds"], np.float32)
    lim = {**pp.LIMITS, **(limits or {})}
    nb = na = 0; vb = {}; va = {}; cc_b = np.zeros((8, 3), int); cc_a = np.zeros((8, 3), int)
    ivb = {}; iva = {}; rem = []; used = 0; kinds = {}; wall = 0.0
    for s in songs:
        f = ROOT / key / f"{s['md5']}.npy"
        if not f.exists(): continue
        used += 1
        probs = np.load(f).astype(np.float32)
        notes, ctx = model_notes(probs, th, s)
        t0 = time.time(); st = {}; out = pp.apply(notes, ctx, limits=limits, stats=st); wall += time.time() - t0
        for k, v in st.items(): kinds[k] = kinds.get(k, 0) + v
        for name, ns, V, I in (("b", notes, vb, ivb), ("a", out, va, iva)):
            for k, v in pp._violation_counts(ns, pp._times(ns, ctx), lim).items(): V[k] = V.get(k, 0) + v
            for k, v in playability_violations(to_events(ns, ctx)).items(): I[k] = I.get(k, 0) + v
        nb += len(notes); na += len(out); rem.append(len(notes) - len(out))
        ref = c.ref(s)
        cc_b += class_counts(to_events(notes, ctx), ref); cc_a += class_counts(to_events(out, ctx), ref)
    r = np.array(rem)
    res = {"ckpt": key, "split": split, "songs": used, "notes_before": nb, "notes_after": na, "removed": nb - na,
           "removed_pct": 100 * (nb - na) / max(1, nb), "removed_per_song_mean": float(r.mean()), "removed_per_song_median": float(np.median(r)),
           "removed_per_song_p90": float(np.percentile(r, 90)), "removed_per_song_max": int(r.max()), "songs_touched": int((r > 0).sum()),
           "viol_per_1000_before": {k: round(1000 * v / nb, 3) for k, v in vb.items()},
           "viol_per_1000_after": {k: round(1000 * v / max(1, na), 3) for k, v in va.items()},
           "viol_counts_before": vb, "viol_counts_after": va,
           "events_playability_before_per_1000": {k: round(1000 * v / nb, 3) for k, v in ivb.items()},
           "events_playability_after_per_1000": {k: round(1000 * v / max(1, na), 3) for k, v in iva.items()},
           "f1_before": round(micro_f1(cc_b), 5), "f1_after": round(micro_f1(cc_a), 5), "stage_removals_by_kind": kinds,
           "apply_seconds_total": round(wall, 1), "limits": lim}
    return res

if __name__ == "__main__":
    key, split = sys.argv[1], sys.argv[2]
    limits = {}
    for a in sys.argv[3:]:
        k, v = a.split("="); limits[k] = float(v)
    res = run(key, split, limits or None)
    print(json.dumps(res, indent=1))
    out = Path("/Volumes/maxone/chartgen/post/play") / f"eval_{key}_{split}{'_' + '_'.join(sys.argv[3:]) if limits else ''}.json"
    out.write_text(json.dumps(res, indent=1))
