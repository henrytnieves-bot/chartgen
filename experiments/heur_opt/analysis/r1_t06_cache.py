"""cache per-song kick candidates + cues for kick thinning sweep. usage: r1_t06_cache.py split"""
import sys, os, pickle, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE))
import kit, base
from r1_rhythm_dump import match_flags
SCR = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_t06_kick_thin_tempo"
split = sys.argv[1]; recs = []
with kit.cpu_slots(1):
    for s in kit.songs(split):
        a = s.blind(); ev = base.predict(a); ref = s.ref
        t, pad = ev.times, ev.pads
        tp = 0; flagk = None
        for c in range(8):
            ei = np.nonzero(pad == c)[0]; ri = np.nonzero(ref.pads == c)[0]
            f, _ = match_flags(t[ei], ref.times[ri]); tp += f.sum()
            if c == 0: flagk = f
        k = np.nonzero(pad == 0)[0]; kt = t[k]; ks = ev.probs[k]
        act = a.act[:, 0]
        fr = np.round(kt * 100).astype(int)
        peak = act[np.clip(fr, 0, len(act) - 1)]
        val = np.ones(len(kt)); 
        for i in range(1, len(kt)):
            a0, a1 = fr[i - 1], fr[i]
            val[i] = act[a0:a1 + 1].min() if a1 > a0 else 1.0
        oth = np.nonzero(pad != 0)[0]; ot = t[oth]
        sn = t[pad == 1]
        def near(x, arr):
            if not len(arr): return np.full(len(x), 9.0)
            j = np.clip(np.searchsorted(arr, x), 1, len(arr) - 1) if len(arr) > 1 else np.zeros(len(x), int)
            return np.minimum(np.abs(arr[j] - x), np.abs(arr[np.maximum(j - 1, 0)] - x))
        hat = t[np.isin(pad, [3, 4, 5, 6, 7, 2])]
        # local snare period
        sp = np.full(len(kt), np.nan)
        if len(sn) > 3:
            d = np.diff(sn); mid = (sn[1:] + sn[:-1]) / 2
            for i, x in enumerate(kt):
                m = (np.abs(mid - x) < 6) & (d > 0.2) & (d < 2.5)
                if m.sum() >= 3: sp[i] = np.median(d[m])
        # local median kick ioi
        recs.append(dict(kt=kt, ks=ks, kf=flagk, peak=peak, val=val, dsn=near(kt, sn), doth=near(kt, ot), dhat=near(kt, hat),
                         sp=sp, TP=int(tp), NE=len(t), NR=len(ref.times), nrk=int((ref.pads == 0).sum())))
        s.free()
pickle.dump(recs, open(f"{SCR}/cache_{split}.pkl", "wb"))
tp = sum(r["TP"] for r in recs); ne = sum(r["NE"] for r in recs); nr = sum(r["NR"] for r in recs)
print(split, len(recs), "F1", 2 * tp / (ne + nr))
