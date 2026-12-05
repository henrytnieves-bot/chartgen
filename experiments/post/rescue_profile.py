"""Step 5: what are the Hook bridge events?  Spectral profile of the listed events versus (a) checkpoint B's own charted crashes / rides / hats / kick-only hits in Hook,
(b) corpus reference: human-charted crashes B also charts, human rides, human hi-hats (tune_small, first 60 songs), measured on the drum stem and on the full mix.
usage: uv run python experiments/post/rescue_profile.py   -> /Volumes/maxone/chartgen/post/rescue/profile.json"""
import sys, json; sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/post")
import numpy as np, librosa
from chartgen import rescue_feats as RF
from chartgen import infer
from chartgen.events import decode
from chartgen.tempo import Grid, quantize
from chartgen.post import Ctx
from chartgen.charts import parse_dot_chart
from pathlib import Path
TH = np.array([0.5, 0.55, 0.55, 0.65, 0.55, 0.7, 0.55, 0.45], np.float32)
BR = [211.45, 213.57, 219.36, 229.50, 236.71, 242.29, 245.35, 246.79, 248.24, 249.66, 251.10, 253.54]; SEC = [138.00, 82.20, 91.62]
z = np.load("/Volumes/maxone/chartgen/post/testsongs/Blues_Traveler_-_Hoo.npz"); P = z["PB"].astype(np.float32); F = z["feats"].astype(np.float32)
ev = decode(P, TH); et, ep = np.asarray(ev.times), np.asarray(ev.pads)
def snap(t, fl):
    f0 = int(round(t * 100)); lo = max(0, f0 - 3); return lo + int(np.argmax(fl[lo:f0 + 4]))
fl = RF.hi_flux(F); hi = RF.high_band(F); base = RF.floor_of(hi)
def stem_feats(F, times, fl=fl, hi=hi, base=base):
    fr = np.array([snap(t, fl) for t in times]); X = RF.feats_at(F, fr, hi, base)
    f = fr + 0
    # extra: tilt (7-20 kHz minus 3-7 kHz level, 0.1-0.4 s after), roughness of the after-spectrum across bands 52-83 (tonal = spiky), low-mid sustain (bands 12-36)
    ext = []
    for k in f:
        a = F[min(len(F) - 1, k + 10):min(len(F), k + 40), :].mean(0)
        ext.append([a[68:84].mean() - a[52:68].mean(), np.abs(np.diff(a[52:84])).mean() / max(a[52:84].mean(), 1e-6), F[k + 15:k + 50, 12:36].mean() - F[max(0, k - 12):max(1, k - 2), 12:36].mean() if k + 50 < len(F) else 0.0])
    return np.hstack([X, np.array(ext, np.float32)])
NAMES = RF.NAMES + ["tilt_hf", "roughness", "lowmid_sus"]
groups = {"bridge events (12)": BR, "section-start events (3)": SEC,
          "B-charted crashes in Hook": et[ep == 7].tolist(), "B-charted rides in Hook": et[ep == 5].tolist(),
          "B-charted hi-hats in Hook bridge 3:30-4:15": et[(ep == 3) & (et > 210) & (et < 255)].tolist(),
          "B kick/snare-only hits in Hook bridge": [t for t in et[np.isin(ep, [0, 1])] if 210 < t < 255 and not (np.abs(et[np.isin(ep, [3, 5, 7])] - t) < 0.1).any()][:60]}
G = {k: stem_feats(F, v) for k, v in groups.items() if len(v)}
# corpus reference (human charts, B probabilities): caught crashes, rides, hi-hats
from common import Corpus
import pickle
c = Corpus(); d = {s["md5"]: s for s in c.songs}; bs = pickle.load(open("/Volumes/maxone/chartgen/post/crash/bundle_tune_small.pkl", "rb"))[:60]
ref = {"corpus: human crash (isolated green) that B also charts": [], "corpus: human ride (blue)": [], "corpus: human hi-hat (yellow)": []}
rng = np.random.default_rng(0)
for b in bs:
    Fs = c.song_feats(d[b["md5"]]); fl2 = RF.hi_flux(Fs); h2 = RF.high_band(Fs); b2 = RF.floor_of(h2)
    ht, hp = np.asarray(b["htimes"]), np.asarray(b["hpads"]); e2 = decode(b["probs"].astype(np.float32), b["th"]); bc = np.sort(np.asarray(e2.times)[np.asarray(e2.pads) == 7])
    g = np.sort(ht[hp == 7]); iso = g[np.diff(np.r_[-9, g]) > 0.4]; iso = [t for t in iso if len(bc) and np.abs(bc - t).min() <= 0.05 and t > 2][:15]
    pools = {"corpus: human crash (isolated green) that B also charts": iso, "corpus: human ride (blue)": rng.permutation(ht[hp == 5])[:15], "corpus: human hi-hat (yellow)": rng.permutation(ht[hp == 3])[:15]}
    for k, v in pools.items():
        v = [t for t in v if 1 < t < len(Fs) / 100 - 3]
        if len(v): ref[k].append(stem_feats(Fs, v, fl2, h2, b2))
for k, v in ref.items(): G[k] = np.vstack(v)
# the same events in the full mix (mp3): is there a bright broadband burst in the mix itself, or only in the stem?
y, sr = librosa.load("test_charts/Blues Traveler - Hook.mp3", sr=22050, mono=True)
S = np.abs(librosa.stft(y, n_fft=1024, hop_length=221)); fq = librosa.fft_frequencies(sr=sr, n_fft=1024); dB = 20 * np.log10(S + 1e-6)   # 100 fps
bright = dB[(fq >= 4000) & (fq < 10000)].mean(0); mid = dB[(fq >= 300) & (fq < 2000)].mean(0)
def mixf(times):
    out = []
    for t in times:
        k = int(round(t * 100)); pre = bright[k - 12:k - 2].mean(); post = bright[k:k + 4].max()
        a = dB[(fq >= 2000) & (fq < 8000)][:, k + 10:k + 40].mean(1)  # after-spectrum 2-8 kHz
        out.append([post - pre, bright[k + 15:k + 50].mean() - pre, bright[k + 50:k + 100].mean() - pre, mid[k + 15:k + 50].mean() - mid[k - 12:k - 2].mean(), (a.max() - np.median(a))])
    return np.array(out)
MN = ["mix_bright_rise_dB", "mix_bright_excess_0.15-0.5s_dB", "mix_bright_excess_0.5-1s_dB", "mix_mid_change_dB", "mix_after_peakiness_dB"]
M = {k: mixf(v) for k, v in groups.items() if len(v)}
rows = {}
print(f"{'group':58s} n   " + " ".join(f"{n[:9]:>9s}" for n in NAMES + MN))
for k in list(G):
    s = np.median(G[k], 0); m = np.median(M[k], 0) if k in M else np.full(len(MN), np.nan)
    rows[k] = {"n": len(G[k]), **{n: round(float(x), 3) for n, x in zip(NAMES + MN, np.r_[s, m])}}
    print(f"{k[:58]:58s} {len(G[k]):3d} " + " ".join(f"{x:9.3f}" for x in np.r_[s, m]))
# how far is each bridge event from each group (nearest-centroid on z-scored stem features of a few robust ones)
sel = [NAMES.index(n) for n in ("rise", "bw", "ex_s", "ex_l", "decay", "ring", "pre", "tilt_hf", "roughness", "rise_lo")]
allv = np.vstack([G[k][:, sel] for k in G]); mu, sd = allv.mean(0), allv.std(0) + 1e-9
cent = {k: ((G[k][:, sel] - mu) / sd).mean(0) for k in G if not k.startswith("bridge") and not k.startswith("section")}
for k in ("bridge events (12)", "section-start events (3)"):
    Z = (G[k][:, sel] - mu) / sd; near = [min(cent, key=lambda g: np.linalg.norm(z_ - cent[g])) for z_ in Z]
    print(k, "nearest group by stem-feature centroid:", {g: near.count(g) for g in set(near)})
    rows[k]["nearest_centroid"] = {g: near.count(g) for g in set(near)}
json.dump(rows, open("/Volumes/maxone/chartgen/post/rescue/profile.json", "w"), indent=1)
