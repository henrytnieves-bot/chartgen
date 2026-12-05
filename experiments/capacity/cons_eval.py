"""Per-note tables: model recall on consensus / contested notes, precision split, peak probabilities. CPU only."""
import sys, pickle
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "src")
import numpy as np, torch
from common import decode_fast
from chartgen.events import TOL
from cons_build import LEVELS, CLASS_NAMES
OUT = "/Volumes/maxone/chartgen/capacity/cons/"
D = pickle.load(open(OUT + "units.pkl", "rb")); units = D["units"]
CK = {"A": "/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt", "B": "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt",
      "S": "/Volumes/maxone/chartgen/checkpoints/sft_big.pt"}
TH = {}
for n, p in CK.items():
    TH[n] = np.asarray(torch.load(p, map_location="cpu", weights_only=False)["thresholds"], np.float32)
TH["S_stored"] = TH["S"].copy()
TH["S"] = np.load("/Volumes/maxone/chartgen/experiments/big_run/train_thresholds.npy").astype(np.float32)  # tuned on training songs (as ceil_model.py)
print({k: v.round(2).tolist() for k, v in TH.items()})

def near(sorted_t, q, tol=TOL):
    """boolean: is there an element of sorted_t within tol of each q."""
    if len(sorted_t) == 0: return np.zeros(len(q), bool)
    i = np.searchsorted(sorted_t, q); lo = sorted_t[np.clip(i - 1, 0, len(sorted_t) - 1)]; hi = sorted_t[np.clip(i, 0, len(sorted_t) - 1)]
    return (np.abs(q - lo) <= tol) | (np.abs(q - hi) <= tol)

res = {}
for mn in "ABS":
    P = np.load(OUT + f"probs_{mn}.npz")
    R = {lv: dict(cons=[], cont=[], ev=[]) for lv in LEVELS}
    for ui, u in enumerate(units):
        pr = P[u["md5"]].astype(np.float32); ev = decode_fast(pr, TH[mn]); T = len(pr)
        for lv, mp in LEVELS.items():
            m = np.array([mp[i] for i in range(8)]); ec = m[ev.pads.astype(int)]; ncls = len(CLASS_NAMES[lv]); sets_ = u[lv]
            for key, tt, cc in (("cons", sets_["cons_t"], sets_["cons_c"]), ("cont", sets_["cont_t"], sets_["cont_c"])):
                found = np.zeros(len(tt), bool)
                for c in range(ncls): sel = cc == c; found[sel] = near(np.sort(ev.times[ec == c]), tt[sel])
                f = np.clip(np.round(tt * 100).astype(int), 0, T - 1)
                peak8 = np.zeros((len(tt), 8), np.float32); emit = np.zeros(len(tt), np.int32)
                for k in range(len(tt)):
                    a, b = max(0, f[k] - 3), min(T, f[k] + 4); peak8[k] = pr[a:b].max(0)
                for pad in range(8): emit |= (near(np.sort(ev.times[ev.pads == pad]), tt) << pad).astype(np.int32)
                R[lv][key].append(dict(unit=np.full(len(tt), ui), cls=cc, t=tt, found=found, peak8=peak8, emit=emit))
            # model events: consensus / contested / neither (same-class, 50 ms)
            cat = np.full(len(ev), 2)  # 2 = neither chart
            for c in range(ncls):
                sel = ec == c
                inc = near(np.sort(sets_["cons_t"][sets_["cons_c"] == c]), ev.times[sel]); ino = near(np.sort(sets_["cont_t"][sets_["cont_c"] == c]), ev.times[sel])
                cat[sel] = np.where(inc, 0, np.where(ino, 1, 2))
            R[lv]["ev"].append(dict(unit=np.full(len(ev), ui), cls=ec, cat=cat, t=ev.times, pad=ev.pads.astype(int)))
    for lv in LEVELS:
        for key in ("cons", "cont", "ev"):
            L = R[lv][key]; R[lv][key] = {k: np.concatenate([x[k] for x in L]) for k in L[0]}
    res[mn] = R; print("done", mn, flush=True)
pickle.dump(dict(res=res, TH=TH), open(OUT + "eval.pkl", "wb"))
