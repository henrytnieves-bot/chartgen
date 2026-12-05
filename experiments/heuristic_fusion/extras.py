"""Precompute per-frame heuristic channels for every corpus song (CPU, multiprocessing).

Output: exp_dir/extras_raw.npy  float16 [n_frames, E] aligned with the corpus memmaps,
        exp_dir/extras.npy      standardised with train-song mean/std (clipped to +-5),
        exp_dir/extras_meta.json channel names + stats.
"""
from __future__ import annotations

import json
import os
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "experiments")
import numpy as np

from common import Corpus, exp_dir, logger
from chartgen import config

NAME = "heuristic_fusion"
SR, HOP, WIN, NFFT = config.SAMPLE_RATE, config.HOP, int(0.08 * config.SAMPLE_RATE), 8192
F = np.fft.rfftfreq(NFFT, 1 / SR)
BAND = (F >= 50) & (F <= 600)
FB = F[BAND]
EDGES = np.geomspace(50, 600, 25)
BIN_ID = np.clip(np.searchsorted(EDGES, FB, side="right") - 1, 0, 23)
NAMES = ([f"act_{k}" for k in ("bd", "sd", "tt", "hh", "cy")]
         + ["logf_dom", "logf_cent", "log_lowE", "pitch_z", "pitch_rank", "cent_z", "low_tt_flag"]
         + [f"band_{i}" for i in range(24)]
         + ["cy_dens", "hh_dens"]
         + [f"song_act_{k}" for k in ("bd", "sd", "tt", "hh", "cy")]
         + ["song_log_ntt", "song_cy_hh_ratio"])
E = len(NAMES)

_model = None


def adtof_act(feats, chunk=4000, overlap=1000):
    """ADTOF activations over overlapping chunks. Memory is ~155 MB per 1k frames, so a whole
    69-minute song in one call needs ~64 GB; chunking bounds it to ~1 GB per worker."""
    global _model
    import torch
    torch.set_num_threads(1)
    if _model is None:
        from adtof_pytorch import create_frame_rnn_model, get_default_weights_path, load_pytorch_weights
        _model = load_pytorch_weights(create_frame_rnn_model(84), get_default_weights_path(), strict=False).eval()
    T = feats.shape[0]
    out = None
    with torch.no_grad():
        for s in range(0, T, chunk):
            a, b = max(0, s - overlap), min(T, s + chunk + overlap)
            p = _model(torch.from_numpy(np.ascontiguousarray(feats[None, a:b, :, None])))[0].numpy()
            if out is None:
                out = np.zeros((T, p.shape[1]), np.float32)
            n = min(chunk, T - s)
            out[s:s + n] = p[s - a:s - a + n]
    return out


def peaks(act, th):
    from adtof_pytorch.post_processing import NotePeakPickingProcessor
    pp = NotePeakPickingProcessor(threshold=th, pre_avg=0.1, post_avg=0.01, pre_max=0.02, post_max=0.01,
                                  combine=0.02, fps=config.FPS)
    return np.array([t for t, _ in pp.process(act)], dtype=np.float64)


def pitch_feats(y, T):
    """Per frame: dominant freq, centroid, low energy, 24 log bands, from the 80 ms after the frame."""
    y = np.concatenate([y, np.zeros(T * HOP + WIN, np.float32)])
    win = np.hanning(WIN).astype(np.float32)
    out = np.zeros((T, 3 + 24), np.float32)
    for a in range(0, T, 1000):
        b = min(T, a + 1000)
        idx = (np.arange(a, b) * HOP)[:, None] + np.arange(WIN)[None, :]
        seg = y[idx] * win
        mag = np.abs(np.fft.rfft(seg, n=NFFT, axis=1))[:, BAND]
        e = mag.sum(1) + 1e-6
        out[a:b, 0] = np.log2(FB[np.argmax(mag, 1)])
        out[a:b, 1] = np.log2((mag * FB).sum(1) / e)
        out[a:b, 2] = np.log(e)
        bands = np.zeros((b - a, 24), np.float32)
        np.add.at(bands.T, BIN_ID, mag.T)
        out[a:b, 3:] = np.log(bands + 1e-3)
    return out


def song_extras(args):
    md5, feats = args
    from chartgen.audio import load_audio
    T = feats.shape[0]
    act = adtof_act(feats.astype(np.float32))
    y = load_audio(config.PROCESSED_DIR / "stems" / f"{md5}.opus", mono=True)[0]
    pf = pitch_feats(y, T)
    th = [0.22, 0.24, 0.32, 0.22, 0.3]
    pk = {k: peaks(act[:, k], th[k]) for k in (2, 3, 4)}
    x = np.zeros((T, E), np.float32)
    x[:, 0:5] = act
    x[:, 5:8] = pf[:, 0:3]
    tt = np.clip(np.round(pk[2] * config.FPS).astype(int), 0, T - 1)
    if len(tt) >= 3:
        # pitch at tom hits: take the frame of max low-band energy within +-2 frames of the peak
        fr = np.array([t - 2 + int(np.argmax(pf[max(0, t - 2):t + 3, 2])) if t >= 2 else t for t in tt])
        lp, lc = pf[fr, 0], pf[fr, 1]
        m, s = np.median(lp), max(np.std(lp), 0.15)
        mc, sc = np.median(lc), max(np.std(lc), 0.1)
        srt = np.sort(lp)
        x[:, 8] = (pf[:, 0] - m) / s
        x[:, 9] = np.searchsorted(srt, pf[:, 0]) / len(srt) - 0.5
        x[:, 10] = (pf[:, 1] - mc) / sc
        x[:, 11] = 1.0
    x[:, 12:36] = pf[:, 3:] - np.median(pf[:, 3:], axis=0, keepdims=True)
    fps = config.FPS
    for j, k in ((36, 4), (37, 3)):
        cnt = np.zeros(T + 1)
        fi = np.clip(np.round(pk[k] * fps).astype(int), 0, T - 1)
        np.add.at(cnt, fi + 1, 1)
        c = np.cumsum(cnt)
        lo, hi = np.clip(np.arange(T) - fps, 0, T), np.clip(np.arange(T) + fps + 1, 0, T)
        x[:, j] = c[hi] - c[lo]
    x[:, 38:43] = act.mean(0)
    x[:, 43] = np.log1p(len(pk[2]))
    x[:, 44] = np.log((len(pk[4]) + 1) / (len(pk[3]) + 1))
    return md5, x.astype(np.float16)


def main():
    from multiprocessing import Pool
    log = logger(NAME)
    c = Corpus()
    n = c.feats.shape[0]
    d = exp_dir(NAME)
    rp, done_p = d / "extras_raw.npy", d / "extras_done.txt"
    # resume: keep rows of songs listed in extras_done.txt (written after each song lands)
    if rp.exists() and done_p.exists():
        raw = np.lib.format.open_memmap(rp, "r+")
        done = set(done_p.read_text().split())
    else:
        raw = np.lib.format.open_memmap(rp, "w+", np.float16, (n, E))
        done = set()
    start = {s["md5"]: s for s in c.songs}
    songs = c.songs if len(sys.argv) < 2 else c.songs[: int(sys.argv[1])]
    todo = [s for s in songs if s["md5"] not in done]
    log(f"extras: {len(songs) - len(todo)} songs already done, {len(todo)} to go")
    done_f = open(done_p, "a")
    t0 = time.time()

    def gen(batch):
        for s in batch:
            yield s["md5"], c.song_feats(s)

    # Peak memory per worker grows with song length (~4.4 GB for the 414k-frame song even with
    # chunked ADTOF, mostly decoded audio), so long songs run one at a time after the rest.
    # maxtasksperchild recycles workers so allocator high-water marks don't accumulate.
    BIG = 100_000
    small, big = [s for s in todo if s["len"] <= BIG], [s for s in todo if s["len"] > BIG]
    i = 0
    for batch, workers in ((small, int(os.environ.get("WORKERS", "3"))), (big, 1)):
        if not batch:
            continue
        with Pool(workers, maxtasksperchild=10) as pool:
            for md5, x in pool.imap_unordered(song_extras, gen(batch), chunksize=1):
                s = start[md5]
                raw[s["start"]:s["start"] + s["len"]] = x
                raw.flush()
                done_f.write(md5 + "\n"); done_f.flush()
                if i % 20 == 0:
                    log(f"extras {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)")
                i += 1
    done_f.close()
    # standardise with train-song statistics only
    tr = np.concatenate([np.arange(s["start"], s["start"] + s["len"], 50) for s in c.train])
    sample = raw[tr].astype(np.float32)
    mu, sd = sample.mean(0), sample.std(0) + 1e-3
    out = np.lib.format.open_memmap(d / "extras.npy", "w+", np.float16, (n, E))
    for a in range(0, n, 500000):
        out[a:a + 500000] = np.clip((raw[a:a + 500000].astype(np.float32) - mu) / sd, -5, 5)
    out.flush()
    (d / "extras_meta.json").write_text(json.dumps({"names": NAMES, "mu": mu.tolist(), "sd": sd.tolist()}, indent=1))
    log(f"extras done: {len(songs)} songs, E={E}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
