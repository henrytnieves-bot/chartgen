"""Per-ADTOF-class detection stats vs charts. usage: r1_detection_stats.py <split> <out.npz> [n]. ANALYSIS ONLY (reads ref)."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, kit
from kit import BD, SD, TT, HH, CY
CLS = {0: BD, 1: SD, 2: TT, 3: HH, 4: TT, 5: CY, 6: TT, 7: CY}
TH = [0.22, 0.24, 0.32, 0.22, 0.30]; LOW = 0.04
N = "BD SD TT HH CY".split()

def peaks_proc(act, th):
    t, s = kit.peaks(act, th, return_strength=True)
    k = np.ones(12, np.float32) / 12
    proc = np.maximum(0, act - np.convolve(np.pad(act, (10, 1), mode="edge"), k, mode="valid"))
    return t, s, proc[np.round(t * 100).astype(int)]

def match(est, ref, tol=0.05):
    me, mr = np.zeros(len(est), bool), np.zeros(len(ref), bool); i = j = 0
    while i < len(est) and j < len(ref):
        d = est[i] - ref[j]
        if abs(d) <= tol: me[i] = mr[j] = True; i += 1; j += 1
        elif d < 0: i += 1
        else: j += 1
    return me, mr

def nearest_off(est, ref):
    if not len(ref) or not len(est): return np.full(len(est), np.nan)
    i = np.clip(np.searchsorted(ref, est), 1, len(ref) - 1) if len(ref) > 1 else np.zeros(len(est), int)
    c = np.stack([ref[np.clip(i - 1, 0, len(ref) - 1)], ref[i]]); d = c - est
    return est - c[np.argmin(np.abs(d), 0), np.arange(len(est))]

R = {f"{k}_{n}": [] for k in N for n in ("proc", "raw", "tp", "off", "sid")}
KICK = {"fp_near2x": 0, "fp_total": 0, "fp_near_snare": 0, "fp_near_kick": 0, "fp_near_cymref": 0, "fp_other": 0,
        "kick2x_n": 0, "kick2x_detected_th": 0, "kick2x_detected_low": 0}
MISS = {"snare_total": 0, "snare_miss": 0, "miss_flam": 0, "miss_with_kick": 0, "miss_lowact_<.1": 0, "miss_no_low_peak": 0, "miss_low_peak_below_th": 0, "miss_conflict_resolved": 0}
RAT = {k: [] for k in ("snare_miss_act", "snare_tp_act")}
refcount = {k: 0 for k in N}
sl = kit.songs(sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else None)
with kit.cpu_slots(1):
  for si, s in enumerate(sl):
    ref, act = s.ref, s.act
    refc = {k: np.sort(ref.times[np.isin(ref.pads, [p for p, c in CLS.items() if c == i])]) for i, k in enumerate(N)}
    for i, k in enumerate(N):
        t, raw, proc = peaks_proc(act[:, i], LOW)
        me, mr = match(t, refc[k]); refcount[k] += len(refc[k])
        R[f"{k}_proc"].append(proc); R[f"{k}_raw"].append(raw); R[f"{k}_tp"].append(me)
        R[f"{k}_off"].append(nearest_off(t, refc[k])); R[f"{k}_sid"].append(np.full(len(t), si))
    # kick analysis at default th
    k2 = s.chart["kick2x"]; t, raw, proc = peaks_proc(act[:, BD], TH[BD]); me, mr = match(t, refc["BD"])
    fp = t[~me]; KICK["fp_total"] += len(fp); KICK["kick2x_n"] += len(k2)
    sn, cy, kk = refc["SD"], np.sort(np.concatenate([refc["HH"], refc["CY"]])), refc["BD"]
    for x in fp:
        if len(k2) and np.min(np.abs(k2 - x)) <= .05: KICK["fp_near2x"] += 1
        elif len(sn) and np.min(np.abs(sn - x)) <= .05: KICK["fp_near_snare"] += 1
        elif len(kk) and np.min(np.abs(kk - x)) <= .12: KICK["fp_near_kick"] += 1
        elif len(cy) and np.min(np.abs(cy - x)) <= .05: KICK["fp_near_cymref"] += 1
        else: KICK["fp_other"] += 1
    if len(k2):
        KICK["kick2x_detected_th"] += int(sum(np.min(np.abs(t - x)) <= .05 for x in k2) if len(t) else 0)
        tl, _, _ = peaks_proc(act[:, BD], LOW); KICK["kick2x_detected_low"] += int(sum(np.min(np.abs(tl - x)) <= .05 for x in k2) if len(tl) else 0)
    # snare misses
    t, raw, proc = peaks_proc(act[:, SD], TH[SD]); me, mr = match(t, refc["SD"]); tl, _, pl = peaks_proc(act[:, SD], LOW)
    MISS["snare_total"] += len(sn)
    for x in sn[~mr]:
        MISS["snare_miss"] += 1
        fr = int(round(x * 100)); a = act[max(0, fr - 3):fr + 4, SD].max(); RAT["snare_miss_act"].append(a)
        d = np.abs(sn - x); d = d[d > 0]
        if len(d) and d.min() <= .1: MISS["miss_flam"] += 1
        if len(kk) and np.min(np.abs(kk - x)) <= .03: MISS["miss_with_kick"] += 1
        if a < .1: MISS["miss_lowact_<.1"] += 1
        j = np.abs(tl - x) <= .05 if len(tl) else np.array([], bool)
        if not j.any(): MISS["miss_no_low_peak"] += 1
        else: MISS["miss_low_peak_below_th"] += 1
    s.free()
    if si % 200 == 0: print(si, flush=True)
out = {k: np.concatenate(v) for k, v in R.items()}
pickle.dump({"R": out, "KICK": KICK, "MISS": MISS, "RAT": {k: np.array(v) for k, v in RAT.items()}, "refcount": refcount}, open(sys.argv[2], "wb"))
print(KICK, MISS, refcount)
