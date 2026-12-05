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
tn_list = [t.name for t in trs]
def conf_all(cls): return np.stack([conf_track(tn, cls) for tn in tn_list])  # [64,3,4]
own = conf_all(base); print("own total", own.sum(0).astype(int).tolist())
def f1(cls):
    out = {}
    for n, (tt, pp) in ev.items():
        if not n.startswith("enst/"): continue
        pp = pp.copy(); idx = np.where(dtr == nid[n])[0]
        cym_ev = np.where(np.isin(pp, [3, 5, 7]))[0]
        assert len(cym_ev) == len(idx), (n, len(cym_ev), len(idx))
        # det events are stored in decode order; same order as cym_ev
        assert np.allclose(tt[cym_ev], dt[idx]), n
        pp[cym_ev] = np.array([3, 5, 7])[cls[idx]]
        out[n[5:]] = Events(tt, pp.astype(np.int8))
    r = enst.score(out, "sep"); rr = enst.score(out, "sep", "real")
    return r, rr
r0, rr0 = f1(base); print("F1 own all", r0["f1"], "real", rr0["f1"], {c: (v["f1"], v["n_est"]) for c, v in r0["per_class"].items()})
R = {"own": own}
variants = {"e3_cnn": lambda s: probs(lambda d: f"e3_d{d}", "cnn", s), "e3_cnnctx": lambda s: probs(lambda d: f"e3_d{d}", "cnnctx", s),
            "e1_cnn": lambda s: probs_e1("cnn", s), "e1_cnnctx": lambda s: probs_e1("cnnctx", s)}
def metr(M):  # M [3,4] -> dict
    n = M.sum(1)
    return {"crash_as_crash": M[2, 2] / n[2], "crash_on_blue": M[2, 1] / n[2], "hat_on_blue": M[0, 1] / n[0], "ride_as_ride": M[1, 1] / n[1]}
rng = np.random.default_rng(0); B = rng.integers(0, 64, (1000, 64))
for vn, fn in variants.items():
    Cs = []; F = []; Fr = []
    for s in range(3):
        p = fn(s); assert not np.isnan(p[isE]).any(); cls = np.where(isE, p.argmax(1), base)
        Cs.append(conf_all(cls)); a, b = f1(cls); F.append(a["f1"]); Fr.append(b["f1"])
    C = np.mean(Cs, 0); R[vn] = C
    print(f"\n== {vn}: total conf (3-seed mean) {np.round(C.sum(0)).astype(int).tolist()}  F1 all per seed {F} (own {r0['f1']}) real {Fr} (own {rr0['f1']})")
    print("  seed-wise crash-as-crash counts", [int(c.sum(0)[2, 2]) for c in Cs], "crash-on-blue", [int(c.sum(0)[2, 1]) for c in Cs], "hat-on-blue", [int(c.sum(0)[0, 1]) for c in Cs], "ride-as-ride", [int(c.sum(0)[1, 1]) for c in Cs])
    mo = metr(own.sum(0)); mn = metr(C.sum(0))
    d = {k: [] for k in mo}; 
    for b in B:
        a1 = metr(own[b].sum(0)); a2 = metr(C[b].sum(0))
        for k in mo: d[k].append(a2[k] - a1[k])
    for k in mo:
        lo, hi = np.percentile(d[k], [2.5, 97.5]); print(f"  {k:15s} own {mo[k]:.3f} ({own.sum(0)[{'crash_as_crash':(2,2),'crash_on_blue':(2,1),'hat_on_blue':(0,1),'ride_as_ride':(1,1)}[k]]:.0f}/{own.sum(0)[{'crash_as_crash':2,'crash_on_blue':2,'hat_on_blue':0,'ride_as_ride':1}[k]].sum():.0f}) new {mn[k]:.3f} diff {mn[k]-mo[k]:+.3f} 95% CI [{lo:+.3f},{hi:+.3f}]")
np.save(O + "vfy_recolour_conf.npy", np.stack([R[k] for k in ["own"] + list(variants)]))
