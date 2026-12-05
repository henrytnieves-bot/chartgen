"""Independent recomputation of EXP 4 (ENST): re-colour inst_all detected cymbal events with saved classifier probs, own matching code,
enst.score F1 before/after, paired bootstrap over tracks.  uv run python experiments/instr/vfy_recolour.py"""
import sys, pickle, glob, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
import enst
from chartgen.events import Events
O = "/Volumes/maxone/chartgen/instruments/osc/"
dm = dict(np.load(O + "det_meta.npz")); ev = pickle.load(open(O + "det_events.pkl", "rb"))
names = [str(n) for n in dm["names"]]; dtr, dt, dpad, dbench = dm["track"], dm["time"], dm["pad"], dm["bench"]
drum = np.array([int(n.split("/")[1][1]) if n.startswith("enst") else 0 for n in names])[dtr]
isE = dbench == "enst"
def probs(job_of, v, seed):
    p = np.full((len(dt), 3), np.nan, np.float32)
    for d in (1, 2, 3):
        z = np.load(O + f"res/cym_{job_of(d)}_{v}_s{seed}.npz"); m = isE & (drum == d); p[m] = z["p_det"][m]
    return p
def probs_e1(v, seed): return np.load(O + f"res/cym_e1_{v}_s{seed}.npz")["p_det"]
base = np.array([{3: 0, 5: 1, 7: 2}[int(x)] for x in dpad])
# ENST reference hits (own parsing; c4 optional excluded)
trs = enst.tracks("sep")
ref = {}
for t in trs:
    h = []
    for tm, l in zip(t.times, t.labels):
        c = enst.REQ.get(str(l)); 
        if c in ("hihat", "ride", "crash"): h.append((float(tm), ("hihat", "ride", "crash").index(c)))
    ref[t.name] = h
nid = {n: i for i, n in enumerate(names)}
evidx = {}
for i in np.where(isE)[0]: evidx.setdefault(int(dtr[i]), []).append(i)
def conf_track(tn, cls):
    M = np.zeros((3, 4))
    ids = np.array(evidx.get(nid["enst/" + tn], []), int)
    et = dt[ids] if len(ids) else np.zeros(0)
    o = np.argsort(et); et, ids = et[o], ids[o]
    for tm, c in ref[tn]:
        col = 3
        if len(et):
            j = np.searchsorted(et, tm); cand = [k for k in (j - 1, j) if 0 <= k < len(et)]
            k = min(cand, key=lambda k: abs(et[k] - tm))
            if abs(et[k] - tm) <= 0.05: col = int(cls[ids[k]])
        M[c, col] += 1
    return M
base = base

CL = ["kick","snare","hihat","ride","crash","high_tom","low_tom"]
def track_cnt(cls):
    out = {}
    for n, (tt, pp) in ev.items():
        if not n.startswith("enst/"): continue
        pp = pp.copy(); idx = np.where(dtr == nid[n])[0]; cym_ev = np.where(np.isin(pp, [3, 5, 7]))[0]
        pp[cym_ev] = np.array([3, 5, 7])[cls[idx]]; out[n[5:]] = Events(tt, pp.astype(np.int8))
    A = np.zeros((len(trs), 3))
    for i, t in enumerate(trs):
        r = enst.score(out, "sep", trs=[t])
        for c in CL:
            v = r["per_class"][c]; A[i] += [round(v["r"] * v["n_ref"]), v["n_est"], v["n_ref"]]
    return A
def F1(A):
    tp, ne, nr = A.sum(0); p = tp / ne; r = tp / nr; return 2 * p * r / (p + r)
own = track_cnt(base); print("own F1", F1(own))
rng = np.random.default_rng(0); B = rng.integers(0, len(trs), (1000, len(trs)))
real = np.array(["_MIDI-" not in t.name for t in trs])
for vn, fn in {"e3_cnn": lambda s: probs(lambda d: f"e3_d{d}", "cnn", s), "e3_cnnctx": lambda s: probs(lambda d: f"e3_d{d}", "cnnctx", s), "e1_cnn": lambda s: probs_e1("cnn", s), "e1_cnnctx": lambda s: probs_e1("cnnctx", s)}.items():
    A = np.mean([track_cnt(np.where(isE, fn(s).argmax(1), base)) for s in range(3)], 0)
    d = np.array([F1(A[b]) - F1(own[b]) for b in B]); lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{vn}: F1 all own {F1(own):.4f} new {F1(A):.4f} diff {F1(A)-F1(own):+.4f} CI [{lo:+.4f},{hi:+.4f}]  (tp/n_est/n_ref own {own.sum(0).tolist()} new {np.round(A.sum(0)).tolist()})")
    ri = np.where(real)[0]; Bi = ri[rng.integers(0, len(ri), (1000, len(ri)))]
    d = np.array([F1(A[b]) - F1(own[b]) for b in Bi]); lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"   real-backing ({len(ri)} tracks): own {F1(own[ri]):.4f} new {F1(A[ri]):.4f} diff {F1(A[ri])-F1(own[ri]):+.4f} CI [{lo:+.4f},{hi:+.4f}]")
