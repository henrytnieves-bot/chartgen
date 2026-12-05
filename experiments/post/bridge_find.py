"""Find song sections from the spectrogram (Laplacian structural segmentation, McFee & Ellis 2014) and profile cymbals per section.
Usage: uv run python experiments/post/bridge_find.py <mp3> <testsong npz> [k]"""
import sys, numpy as np, librosa, scipy, sklearn.cluster
sys.path.insert(0, "src")
from chartgen.events import candidates
mp3, npz, K = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 6
y, sr = librosa.load(mp3, sr=22050, mono=True)
hop = 512
C = librosa.amplitude_to_db(np.abs(librosa.cqt(y, sr=sr, hop_length=hop, bins_per_octave=36, n_bins=36 * 7)), ref=np.max)
tempo, beats = librosa.beat.beat_track(y=y, sr=sr, hop_length=hop, trim=False)
Cs = librosa.util.sync(C, beats, aggregate=np.median)
bt = librosa.frames_to_time(librosa.util.fix_frames(beats, x_min=0), sr=sr, hop_length=hop)
R = librosa.segment.recurrence_matrix(Cs, width=3, mode="affinity", sym=True)
Rf = scipy.ndimage.median_filter(R, size=(1, 7))
Rf = librosa.segment.path_enhance(Rf, 15) if hasattr(librosa.segment, "path_enhance") else Rf
M = librosa.util.sync(librosa.feature.mfcc(y=y, sr=sr, hop_length=hop), beats)
pd = np.sum(np.diff(M, axis=1) ** 2, axis=0); sig = np.median(pd)
Rp = np.diag(np.exp(-pd / sig), k=1) + np.diag(np.exp(-pd / sig), k=-1)
dp, df = np.sum(Rp, axis=1), np.sum(Rf, axis=1)
mu = dp.dot(dp + df) / np.sum((dp + df) ** 2)
A = mu * Rf + (1 - mu) * Rp
L = scipy.sparse.csgraph.laplacian(A, normed=True)
_, evecs = scipy.linalg.eigh(L)
evecs = scipy.ndimage.median_filter(evecs, size=(9, 1))
X = evecs[:, :K] / (np.cumsum(evecs ** 2, axis=1) ** 0.5)[:, K - 1:K].clip(1e-9)
lab = sklearn.cluster.KMeans(n_clusters=K, n_init=10, random_state=0).fit_predict(X)
# smooth labels (min section 8 beats)
for _ in range(3):
    b = np.flatnonzero(np.diff(lab)) + 1; segs = np.split(np.arange(len(lab)), b)
    for s in segs:
        if len(s) < 8 and s[0] > 0: lab[s] = lab[s[0] - 1]
b = np.concatenate([[0], np.flatnonzero(np.diff(lab)) + 1, [len(lab)]])
z = np.load(npz); F = z["feats"].astype(np.float32); dur = len(F) / 100
# crash-like evidence straight from the drum-stem spectrogram: broadband high-band onset followed by sustained high-band energy
hi = F[:, 56:].mean(1); mid = F[:, 20:56].mean(1)
flux = np.maximum(0, np.diff(F[:, 56:], axis=0, prepend=F[:1, 56:])).sum(1)
pk = scipy.signal.find_peaks(flux, height=np.percentile(flux, 90), distance=12)[0]
def sustain(f):  # mean high-band level 0.1-0.5 s after the onset minus the 0.1 s before it
    return hi[f + 10:f + 50].mean() - hi[max(0, f - 12):max(1, f - 2)].mean() if f + 50 < len(hi) else -9
sus = np.array([sustain(f) for f in pk]); thr = np.percentile(sus, 85)
crashlike = pk[sus >= thr] / 100
out = {}
for n, thg, thb, thy in (("A", .30, .40, .60), ("B", .45, .70, .65)):
    P = z["P" + n].astype(np.float32); c = candidates(P)
    out[n] = {k: np.flatnonzero(c[:, col] & (P[:, col] >= th)) / 100 for k, col, th in (("G", 7, thg), ("B", 5, thb), ("Y", 3, thy))}
    out[n]["Gsub"] = np.flatnonzero(c[:, 7] & (P[:, 7] >= 0.15) & (P[:, 7] < thg)) / 100
print(f"tempo {float(np.atleast_1d(tempo)[0]):.1f} bpm, {len(bt)} beats, {dur:.0f} s; crash-like spectrogram onsets total {len(crashlike)} (sustain thr {thr:.3f})")
print("section     label  len  | spectro crash-like | model B: green blue yellow green-nearmiss | model A: green blue yellow | mix RMS dB  centroid Hz")
rms = librosa.feature.rms(y=y, hop_length=hop)[0]; cen = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
ft = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
rows = []
for i in range(len(b) - 1):
    t0 = bt[b[i]]; t1 = bt[b[i + 1]] if b[i + 1] < len(bt) else dur
    cnt = lambda a: int(((a >= t0) & (a < t1)).sum()); m = (ft >= t0) & (ft < t1)
    rows.append((t0, t1, int(lab[b[i]])))
    print(f"{int(t0//60)}:{t0%60:04.1f}-{int(t1//60)}:{t1%60:04.1f}   {'ABCDEFGH'[lab[b[i]]]}   {t1-t0:5.1f} | {cnt(crashlike):3d} | {cnt(out['B']['G']):3d} {cnt(out['B']['B']):3d} {cnt(out['B']['Y']):3d} {cnt(out['B']['Gsub']):3d} | {cnt(out['A']['G']):3d} {cnt(out['A']['B']):3d} {cnt(out['A']['Y']):3d} | {20*np.log10(rms[m].mean()+1e-9):6.1f} {cen[m].mean():7.0f}")
tot = {}
for t0, t1, l in rows: tot[l] = tot.get(l, 0) + t1 - t0
print("label totals (s):", {"ABCDEFGH"[k]: round(v, 1) for k, v in sorted(tot.items())})
np.savez("/Volumes/maxone/chartgen/post/bridge/" + npz.split("/")[-1][:12] + "_sections.npz", rows=np.array(rows), crashlike=crashlike)
