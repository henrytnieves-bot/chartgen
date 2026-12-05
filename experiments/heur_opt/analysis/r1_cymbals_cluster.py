"""ANALYSIS: per-song 2-means on CY-hit spectra (onset 3 frames + tail 10-25 frames, 84 bands pooled by 3) vs ref ride/crash lane."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import CY
from sklearn.cluster import KMeans
tot = 0; ok_c = 0; ok_maj = 0; ok_base = 0; ok_fixed = 0; fixed_n = 0
rows = []
with kit.cpu_slots(1):
    for s in kit.songs("tune_small"):
        a = s.blind(); ref = s.ref; h = base.detect(a)
        rm = np.isin(ref.pads, [5, 7]); rt, rp = ref.times[rm], ref.pads[rm]
        t = h[CY][0]
        if len(t) < 10 or len(rt) < 10: s.free(); continue
        F = a.feats; lane = np.full(len(t), -1)
        for i, x in enumerate(t):
            j = np.argmin(np.abs(rt - x))
            if abs(rt[j] - x) <= 0.05: lane[i] = rp[j]
        keep = lane >= 0
        if keep.sum() < 10 or len(set(lane[keep])) < 2: s.free(); continue
        feats = []
        for x in t:
            f = min(int(round(x * 100)), len(F) - 30)
            on = F[f:f + 3].mean(0); tail = F[f + 10:f + 25].mean(0)
            on = on.reshape(28, 3).mean(1); tail = tail.reshape(28, 3).mean(1)
            feats.append(np.concatenate([on - on.mean(), tail - on]))
        Z = np.array(feats)[keep]; Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-6); y = lane[keep] == 5
        km = KMeans(2, n_init=5, random_state=0).fit(Z); c = km.labels_
        acc = max(((c == 1) == y).mean(), ((c == 0) == y).mean())
        n = len(y); tot += n; ok_c += acc * n; ok_maj += max(y.mean(), 1 - y.mean()) * n
        # fixed mapping: cluster with more decay (tail-on larger at high bands) = crash
        dec = [Z[c == k, 28 + 14:].mean() if (c == k).any() else -9 for k in (0, 1)]
        crash = int(np.argmax(dec)); acc_fixed = ((c != crash) == y).mean(); ok_fixed += acc_fixed * n
        s.free()
print("songs-hit total", tot, "cluster-oracle-map acc", round(ok_c / tot, 3), "majority acc", round(ok_maj / tot, 3), "fixed-map(decay=crash) acc", round(ok_fixed / tot, 3))
