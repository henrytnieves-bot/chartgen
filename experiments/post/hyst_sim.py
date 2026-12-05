"""Chart-level simulation of the crashrun stage (and of the plain lower-g-threshold comparison) on a split, checkpoint B cached probabilities,
chart's own beat grid.  Library + CLI:  hyst_sim.py <split> [chain]   (default: baseline / default params only)"""
import sys, copy, json, collections
sys.path.insert(0, "experiments/post"); sys.path.insert(0, "experiments")
import numpy as np
from crash_data import load
import streams_lib as L
from chartgen import post_crashrun as H, infer
from chartgen.events import Events, class_counts, micro_f1, prf
from chartgen.post import Ctx
from chartgen.tempo import Grid
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
MERGE = {7: 5, 6: 4}
OUT = L.POST / "hyst"

def remap(ev, mp): return Events(np.asarray(ev.times, float), np.array([mp.get(int(x), int(x)) for x in ev.pads], np.int8))

def near(t, ref, tol=0.05):
    if len(ref) == 0: return np.zeros(len(t), bool)
    i = np.searchsorted(ref, t); a = np.abs(t - ref[np.clip(i, 0, len(ref) - 1)]); b = np.abs(t - ref[np.clip(i - 1, 0, len(ref) - 1)])
    return np.minimum(a, b) <= tol

def prepare(split, th=TH):
    out = []
    for sg in load(split):
        P = sg["probs"].astype(np.float32); grid = Grid(sg["knots"], [], [])
        th_ = np.array(th, np.float32)
        out.append({"md5": sg["md5"], "P": P, "grid": grid, "th": th_, "ref": Events(sg["htimes"], sg["hpads"]),
                    "base": L.model_notes(P, th_, grid)})
    return out

def ctx_of(sg, th=None):
    return Ctx(probs=sg["P"], feats=None, drums_mono=np.zeros(1, np.float32), grid=sg["grid"], thresholds=sg["th"] if th is None else th)

def new_acc(): return {"s": np.zeros((8, 3), np.int64), "m": np.zeros((8, 3), np.int64), "notes": 0, "songs": 0,
                       "add": 0, "add_green": 0, "add_bg": 0, "add_hat": 0, "add_ride": 0, "add_none": 0,
                       "rep_y": 0, "rep_b": 0, "rep_y_hum_hat": 0, "rep_y_hum_green": 0, "rep_y_hum_ride": 0, "rep_y_hum_bg": 0,
                       "rep_b_hum_ride": 0, "rep_b_hum_green": 0, "rep_b_hum_hat": 0, "rep_b_hum_bg": 0}

def score_song(acc, sg, out, base):
    ref = sg["ref"]; e = L.notes_to_events(out)
    acc["s"] += class_counts(e, ref); acc["m"] += class_counts(remap(e, MERGE), remap(ref, MERGE)); acc["notes"] += len(out); acc["songs"] += 1
    ht, hp = ref.times, np.asarray(ref.pads)
    hg, hb, hy = np.sort(ht[hp == 7]), np.sort(ht[hp == 5]), np.sort(ht[hp == 3]); hbg = np.sort(np.concatenate([hg, hb]))
    ob = {(n.tick, int(n.pad)) for n in base}; oo = {(n.tick, int(n.pad)) for n in out}
    add = np.array([n.time for n in out if int(n.pad) == 7 and (n.tick, 7) not in ob])
    acc["add"] += len(add)
    if len(add):
        g, bg, y, b = near(add, hg), near(add, hbg), near(add, hy), near(add, hb)
        acc["add_green"] += int(g.sum()); acc["add_bg"] += int(bg.sum()); acc["add_hat"] += int(y.sum()); acc["add_ride"] += int(b.sum())
        acc["add_none"] += int((~(g | y | b)).sum())
    for n in base:
        if int(n.pad) in (3, 5) and (n.tick, int(n.pad)) not in oo:
            k = "y" if int(n.pad) == 3 else "b"; acc["rep_" + k] += 1
            t = np.array([n.time]); acc[f"rep_{k}_hum_hat"] += int(near(t, hy)[0]); acc[f"rep_{k}_hum_ride"] += int(near(t, hb)[0])
            acc[f"rep_{k}_hum_green"] += int(near(t, hg)[0]); acc[f"rep_{k}_hum_bg"] += int(near(t, hbg)[0])

def summarize(acc):
    s, m = acc["s"], acc["m"]
    d = {"songs": acc["songs"], "f1_strict": round(micro_f1(s), 5), "f1_merged": round(micro_f1(m), 5), "notes": acc["notes"],
         "crash_PRF": [round(x, 4) for x in prf(*s[7])], "ride_PRF": [round(x, 4) for x in prf(*s[5])], "hat_PRF": [round(x, 4) for x in prf(*s[3])],
         "cym_bg_PRF": [round(x, 4) for x in prf(*m[5])]}
    for k in acc:
        if k not in ("s", "m", "notes", "songs"): d[k] = acc[k]
    return d

def run(songs, params=None, th_low=None, chain=None, log=lambda *_: None):
    """params: stage params (None = no stage). th_low: g_cym decode threshold override (comparison). chain: tuple of infer stages applied after."""
    acc = new_acc()
    for sg in songs:
        base = sg["base"]; ctx = ctx_of(sg)
        if th_low is not None:
            th2 = sg["th"].copy(); th2[7] = th_low
            base = L.model_notes(sg["P"], th2, sg["grid"]); ctx = ctx_of(sg, th2)
        out = H.apply(list(base), ctx, params) if params is not None else list(base)
        if chain:
            out, _ = infer.postprocess(out, ctx, chain, log=lambda *_: None)
        ref = sg["base"]
        if chain:  # added / replaced notes are counted against the same chain without the stage
            if ("off", chain) not in sg:
                sg[("off", chain)] = infer.postprocess(list(sg["base"]), ctx_of(sg), chain, log=lambda *_: None)[0]
            ref = sg[("off", chain)]
        score_song(acc, sg, out, ref)
    return summarize(acc)

def with_(**kw):
    p = copy.deepcopy(H.PARAMS); p.update(kw); return p

if __name__ == "__main__":
    import time
    split = sys.argv[1]; t0 = time.time(); S = prepare(split); print(split, len(S), "songs prepared", round(time.time() - t0), "s", flush=True)
    for nm, kw in (("off", None), ("default", {})):
        t0 = time.time(); r = run(S, None if kw is None else with_(**kw)); print(nm, json.dumps(r), round(time.time() - t0), "s", flush=True)
