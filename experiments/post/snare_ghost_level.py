"""Ghost vs normal on HUMAN charts: for each charted snare (ref time) compute level features and the song reference
(median level of the song's normal snares that are on beats 2/4... approximated by the upper-half normal snares), AUC of relative level.
Uses train songs only (val excluded). Output: OUT/ghost_level.json + ghost_level_rows.pkl"""
import sys; sys.path.insert(0, "experiments/post")
import pickle, json
from snare_lib import *
from scipy.ndimage import maximum_filter1d, minimum_filter1d

def curves(F):
    out = {}
    for k, S in {"all": F.sum(1), "mid": F[:, 30:75].sum(1), "hi": F[:, 50:84].sum(1)}.items():
        out["lv_" + k] = maximum_filter1d(S, 5, origin=-2) - minimum_filter1d(S, 9, origin=4)
    return out

if __name__ == "__main__":
    c, by = corpus()
    gt = pickle.load(open(OUT / "snare_dyn_gt.pkl", "rb"))
    val = {s["md5"] for s in c.val}
    rows = []
    for m, d in gt.items():
        if m in val: continue
        s = by[m]; ref = c.ref(s)
        t = np.sort(ref.times[ref.pads == 1])
        F = c.song_feats(s); cv = curves(F)
        f = np.clip(np.round(t * 100).astype(int), 0, len(F) - 1)
        for k, v in cv.items():
            pass
        L = {k: v[f] for k, v in cv.items()}
        ng = int((d == 1).sum())
        for i in range(len(t)):
            rows.append(dict(md5=m, dyn=int(d[i]), time=float(t[i]), n_ghost_song=ng, n_snare=len(t), **{k: float(L[k][i]) for k in L}))
    pickle.dump(rows, open(OUT / "ghost_level_rows.pkl", "wb"))
    print(len(rows), "snares")
