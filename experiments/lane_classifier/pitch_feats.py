"""CPU: frame-level tom-pitch descriptors from the drum stem (same window as chartgen.heuristic.tom_pitch:
80 ms after the frame start, Hann, 8192-pt FFT). Output exp_dir/pitch/<md5>.npy float16 [T, 11]:
 0 dominant freq 60-600 Hz, 1 dominant freq 40-250 Hz, 2 log energy 60-600, 3 centroid 60-600,
 4-9 log band-energy share in 6 log bands 50-800 Hz, 10 log total energy (whole spectrum).
"""
import sys
sys.path.insert(0, "experiments")
from multiprocessing import Pool
import numpy as np
from common import Corpus, exp_dir
from chartgen import audio, config

D = exp_dir("lane_classifier") / "pitch"
D.mkdir(exist_ok=True)
SR, HOP, W, N = config.SAMPLE_RATE, config.HOP, int(0.08 * config.SAMPLE_RATE), 8192
f = np.fft.rfftfreq(N, 1 / SR)
b1 = (f >= 60) & (f <= 600)
b2 = (f >= 40) & (f <= 250)
edges = np.geomspace(50, 800, 7)
win = np.hanning(W).astype(np.float32)


def one(args):
    md5, T = args
    out = D / f"{md5}.npy"
    if out.exists():
        return md5
    x = audio.load_audio(config.PROCESSED_DIR / "stems" / f"{md5}.opus", mono=True)[0]
    x = np.concatenate([x, np.zeros(W + T * HOP, np.float32)])
    res = np.zeros((T, 11), np.float32)
    for a in range(0, T, 1000):
        b = min(T, a + 1000)
        idx = (np.arange(a, b) * HOP)[:, None] + np.arange(W)[None]
        spec = np.abs(np.fft.rfft(x[idx] * win, n=N, axis=1)).astype(np.float32)
        s1 = spec[:, b1]; s2 = spec[:, b2]
        res[a:b, 0] = f[b1][np.argmax(s1, 1)]
        res[a:b, 1] = f[b2][np.argmax(s2, 1)]
        e1 = (s1 ** 2).sum(1)
        res[a:b, 2] = np.log(e1 + 1e-6)
        res[a:b, 3] = (s1 ** 2 @ f[b1]) / (e1 + 1e-9)
        bands = np.stack([(spec[:, (f >= lo) & (f < hi)] ** 2).sum(1) for lo, hi in zip(edges[:-1], edges[1:])], 1)
        res[a:b, 4:10] = np.log(bands / (bands.sum(1, keepdims=True) + 1e-9) + 1e-4)
        res[a:b, 10] = np.log((spec ** 2).sum(1) + 1e-6)
    tmp = out.with_name(md5 + ".tmp.npy")
    np.save(tmp, res.astype(np.float16)); tmp.replace(out)
    return md5


if __name__ == "__main__":
    c = Corpus()
    jobs = [(s["md5"], s["len"]) for s in (c.val + c.train)]
    if "--smoke" in sys.argv:
        jobs = jobs[:1]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 3) as p:
        for i, m in enumerate(p.imap_unordered(one, jobs)):
            if i % 20 == 0:
                print(i, len(jobs), flush=True)
    print("done", flush=True)
