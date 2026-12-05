"""Alignment proof: recompute Demucs drum-stem features for the 2 shortest chart songs, compare with the cache; also mix vs stem lag."""
import sys, os, json, shutil
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity")
import numpy as np
from fit_common import *
from pathlib import Path
from chartgen import audio
from chartgen.sng import SngPackage

c = Corpus(); sel = json.load(open(SEL)); res = []
def xcorr_lag(a, b, maxlag=20):
    a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
    best = max(range(-maxlag, maxlag + 1), key=lambda k: (a[max(0, k):len(a) + min(0, k)] * b[max(0, -k):len(b) + min(0, -k)]).mean())
    return best
def flux(f): return np.maximum(0, np.diff(f, axis=0)).sum(1)
for s in sorted(sel["chart"], key=lambda s: s["len"])[:2]:
    song = c.train[s["idx"]]; cache = c.song_feats(song)
    work = Path(f"/Volumes/maxone/chartgen/tmp/fit_{s['md5']}"); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    pkg = SngPackage(f"/Volumes/maxone/chartgen/raw/{s['md5']}.sng")
    pkg.extract(work, only={n for n in pkg.files if Path(n).suffix.lower() in audio.AUDIO_EXT})
    mix = audio.load_audio(audio.mix_to_wav(audio.audio_stems(work), work / "mix.wav"))
    drums = audio.separate(mix)["drums"].mean(0); shutil.rmtree(work, ignore_errors=True)
    f = audio.features(drums); n = min(len(f), len(cache))
    mixf = np.load(f"{OUT}/mix_feats/{s['md5']}.npy").astype(np.float32)
    r = {"md5": s["md5"], "frames_recomputed": len(f), "frames_cache": len(cache),
         "corr_all_values": float(np.corrcoef(f[:n].ravel(), cache[:n].ravel())[0, 1]),
         "max_abs_diff": float(np.abs(f[:n] - cache[:n]).max()), "mean_abs_diff": float(np.abs(f[:n] - cache[:n]).mean()),
         "corr_flux": float(np.corrcoef(flux(f[:n]), flux(cache[:n]))[0, 1]),
         "lag_frames_recomputed_vs_cache_flux": xcorr_lag(flux(f[:n]), flux(cache[:n])),
         "lag_frames_mix_vs_cachestem_flux": xcorr_lag(flux(mixf), flux(cache)),
         "corr_flux_mix_vs_stem": float(np.corrcoef(flux(mixf), flux(cache))[0, 1]),
         "lag_frames_mix_vs_cachestem_energy": xcorr_lag(mixf.mean(1), cache.mean(1))}
    print(json.dumps(r), flush=True); res.append(r)
json.dump(res, open(f"{OUT}/alignment.json", "w"), indent=1)
