"""(4) stem vs mix: alignment lag (3 signals) and rank of high-band flux at A's no-signal bg_cym consensus misses. CPU only."""
import sys, os, pickle, shutil
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from common import Corpus
from chartgen import audio, config
from chartgen.sng import SngPackage
OUT = "/Volumes/maxone/chartgen/capacity/cons/"
units = pickle.load(open(OUT + "units.pkl", "rb"))["units"]; res = pickle.load(open(OUT + "eval.pkl", "rb"))["res"]["A"]["merged"]["cons"]
c = Corpus(); by = {s["md5"]: s for s in c.songs}
fb = audio._adtof_processor().filterbank; fr = (fb * (np.arange(fb.shape[1]) * 44100 / 2048)[None]).sum(1) / np.maximum(fb.sum(1), 1e-9)
hb = np.nonzero(fr >= 5000)[0]
def flux(x, bands): e = x[:, bands].mean(1); return np.maximum(np.r_[0, np.diff(e)], 0)
def xc(a, b, L=8):
    n = min(len(a), len(b)); a, b = a[:n], b[:n]; out = {}
    for k in range(-L, L + 1):
        x = a[max(0, k):n + min(0, k)]; y = b[max(0, -k):n + min(0, -k)]; out[k] = np.corrcoef(x, y)[0, 1]
    return max(out, key=out.get), out
for ui in (17, 25, 19, 14):
    u = units[ui]; md5 = u["md5"]
    work = Path(config.DATA_ROOT / "tmp" / ("vfy_" + md5)); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    try:
        pkg = SngPackage(config.DATA_ROOT / "raw" / f"{md5}.sng"); names = [n for n in pkg.files if Path(n).suffix.lower() in audio.AUDIO_EXT]; pkg.extract(work, only=set(names))
        mf = audio.features(audio.load_audio(audio.mix_to_wav(audio.audio_stems(work), work / "mix.wav")).mean(0))
    finally: shutil.rmtree(work, ignore_errors=True)
    sf = c.song_feats(by[md5]); n = min(len(sf), len(mf))
    s = u["merged"]; human = np.r_[s["cons_t"], s["cont_t"]]; f = np.round(human * 100).astype(int); f = f[(f > 5) & (f < n - 5)]
    lags = [xc(flux(sf, hb), flux(mf, hb))[0], xc(flux(sf, np.arange(84)), flux(mf, np.arange(84)))[0]]
    # lag via event-triggered average: peak position of mean flux around human notes, stem vs mix
    def eta(x):
        fl = flux(x, hb); w = np.array([fl[k - 5:k + 6] for k in f]).mean(0); return int(np.argmax(w)) - 5
    # rank test on A's no-signal bg_cym misses of this unit
    m = (res["unit"] == ui) & (res["cls"] == 5) & (~res["found"]) & (res["peak8"][:, [5, 7]].max(1) < 0.05); t = res["t"][m]; tf = np.round(t * 100).astype(int)
    ok = np.ones(n, bool)
    for k in f: ok[max(0, k - 15):k + 16] = False
    out = {}
    for nm, x in (("stem", sf), ("mix", mf)):
        fl = flux(x, hb); sm = np.array([fl[max(0, k - 2):k + 3].max() for k in range(n)]); bgv = sm[ok]; hit = np.array([sm[min(n - 1, k)] for k in tf])
        out[nm] = (float(np.median((bgv[None] < hit[:, None]).mean(1))) if len(tf) else float("nan"), float((((bgv[None] < hit[:, None]).mean(1)) >= 0.9).mean()) if len(tf) else float("nan"))
    print(f"unit {ui} {u['name'][:22]}: frames stem {len(sf)} mix {len(mf)}; xcorr lag (hb flux, full-band flux) {lags}; event-triggered peak offset stem {eta(sf)} mix {eta(mf)}; n no-sig misses {len(tf)}; (median rank, frac>=0.9) stem {out['stem']} mix {out['mix']}", flush=True)
