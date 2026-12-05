"""ANALYSIS: does crash-vs-ride (CY-src b vs g) correlate with beat/downbeat position, and how well would a self-derived grid work (oracle beats here)?"""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt/analysis")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit
from r1_cymbals_feats import COLS, OUT
from scipy.stats import rankdata
X = np.load(OUT + "hits_tune_small.npy"); C = {c: X[:, i] for i, c in enumerate(COLS)}
lane, src, song, t = C["ref_lane"], C["src"], C["song"].astype(int), C["t"]
songs = kit.songs("tune_small")
db = np.zeros(len(X)); bt = np.zeros(len(X)); ok = np.zeros(len(X), bool)
for si, s in enumerate(songs):
    ch = s.chart; idx = np.nonzero(song == si)[0]
    if not len(idx) or len(ch.get("downbeats", [])) < 2 or len(ch.get("beats", [])) < 2: continue
    d = np.asarray(ch["downbeats"], float); b = np.asarray(ch["beats"], float)
    for i in idx:
        db[i] = np.min(np.abs(d - t[i])); bt[i] = np.min(np.abs(b - t[i])); ok[i] = True
    s.free()
def auc(x, y):
    r = rankdata(x); n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
m = ok & (src == 1) & ((lane == 5) | (lane == 7)); y = lane[m] == 5
print("CY-src b-vs-g n", m.sum(), "AUC(ride) dist_to_downbeat", round(auc(db[m], y), 3), "dist_to_beat", round(auc(bt[m], y), 3))
for nm, mask in (("on downbeat (<60ms)", db < .06), ("off downbeat", db >= .06), ("on beat <60ms", bt < .06), ("off beat", bt >= .06)):
    mm = m & mask; print(f"  {nm:22s} n {mm.sum():6d} frac ride(b) {(lane[mm]==5).mean():.3f}")
m3 = ok & (src == 1) & (lane >= 0)
for nm, mask in (("on downbeat", db < .06), ("off downbeat", db >= .06)):
    mm = m3 & mask; print(f"  CY-src all-lane {nm}: y {np.mean(lane[mm]==3):.3f} b {np.mean(lane[mm]==5):.3f} g {np.mean(lane[mm]==7):.3f}")
# isolated + on downbeat => crash?
iso = C["n_cy1"] <= 1
for nm, mask in (("downbeat&isolated", (db < .06) & iso), ("downbeat&dense", (db < .06) & ~iso), ("off&isolated", (db >= .06) & iso)):
    mm = m & mask; print(f"  {nm:22s} n {mm.sum():6d} frac ride(b) {(lane[mm]==5).mean():.3f}")
