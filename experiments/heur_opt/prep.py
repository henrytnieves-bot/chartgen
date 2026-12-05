"""One-time prep for heuristic optimisation: per-frame ADTOF activations and a 4 kHz copy of the
drum stem for EVERY corpus song, as memmaps aligned with the cache_big corpus memmaps.

  $DATA/experiments/heur_opt/act.npy      float16 [n_frames, 5]   ADTOF BD, SD, TT, HH, CY (chunked inference)
  $DATA/experiments/heur_opt/audio4k.npy  float16 [n_frames * 40] drum stem, mono, 4 kHz (40 samples per frame)
  $DATA/experiments/heur_opt/prep_done.txt  md5 per finished song (resume)

Usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big WORKERS=3 uv run python experiments/heur_opt/prep.py
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path(os.environ.get("CHARTGEN_DATA", "/Volumes/maxone/chartgen"))
CACHE = Path(os.environ.get("CHARTGEN_CACHE", DATA / "cache_big"))
OUT = DATA / "experiments" / "heur_opt"
SR4, SPF = 4000, 40  # 4 kHz, 40 samples per 100-fps frame
THREADS = int(os.environ.get("THREADS", "3"))

_model = None


def adtof_act(feats: np.ndarray, chunk: int = 4000, overlap: int = 1000) -> np.ndarray:
    """~155 MB per 1k frames unchunked, so run overlapping chunks (<= ~1 GB per worker)."""
    global _model
    import torch
    torch.set_num_threads(THREADS)
    if _model is None:
        from adtof_pytorch import create_frame_rnn_model, get_default_weights_path, load_pytorch_weights
        _model = load_pytorch_weights(create_frame_rnn_model(84), get_default_weights_path(), strict=False).eval()
    T = feats.shape[0]
    out = np.zeros((T, 5), np.float32)
    with torch.no_grad():
        for s in range(0, T, chunk):
            a, b = max(0, s - overlap), min(T, s + chunk + overlap)
            p = _model(torch.from_numpy(np.ascontiguousarray(feats[None, a:b, :, None])))[0].numpy()
            n = min(chunk, T - s)
            out[s:s + n] = p[s - a:s - a + n]
    return out


def work(args):
    md5, feats = args
    T = feats.shape[0]
    act = adtof_act(feats.astype(np.float32))
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(DATA / "processed" / "stems" / f"{md5}.opus"),
           "-f", "f32le", "-ac", "1", "-ar", str(SR4), "-"]
    y = np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, dtype=np.float32)
    a = np.zeros(T * SPF, np.float32)
    n = min(len(y), T * SPF)
    a[:n] = y[:n]
    return md5, act.astype(np.float16), a.astype(np.float16), len(y)


def main():
    from multiprocessing import Pool
    OUT.mkdir(parents=True, exist_ok=True)
    with open(CACHE / "songs.pkl", "rb") as f:
        meta = pickle.load(f)
    songs, n = meta["songs"], meta["n_frames"]
    feats = np.load(CACHE / "feats.npy", mmap_mode="r")
    ap, up, dp = OUT / "act.npy", OUT / "audio4k.npy", OUT / "prep_done.txt"
    if ap.exists() and up.exists() and dp.exists():
        act = np.lib.format.open_memmap(ap, "r+")
        aud = np.lib.format.open_memmap(up, "r+")
        done = set(dp.read_text().split())
    else:
        act = np.lib.format.open_memmap(ap, "w+", np.float16, (n, 5))
        aud = np.lib.format.open_memmap(up, "w+", np.float16, (n * SPF,))
        done = set()
    by = {s["md5"]: s for s in songs}
    order = [s for s in songs if s["split"] == "val"] + [s for s in songs if s["split"] != "val"]
    todo = [s for s in order if s["md5"] not in done]
    print(f"{time.strftime('%T')} prep: {len(done)} done, {len(todo)} to go", flush=True)
    done_f = open(dp, "a")
    t0 = time.time()

    def gen(batch):
        for s in batch:
            yield s["md5"], np.asarray(feats[s["start"]:s["start"] + s["len"]])

    BIG = 100_000
    small, big = [s for s in todo if s["len"] <= BIG], [s for s in todo if s["len"] > BIG]
    i = 0
    for batch, workers in ((small, int(os.environ.get("WORKERS", "3"))), (big, 1)):
        if not batch:
            continue
        with Pool(workers, maxtasksperchild=40) as pool:
            for md5, a, y, ny in pool.imap_unordered(work, gen(batch), chunksize=1):
                s = by[md5]
                act[s["start"]:s["start"] + s["len"]] = a
                aud[s["start"] * SPF:(s["start"] + s["len"]) * SPF] = y
                done_f.write(md5 + "\n"); done_f.flush()
                i += 1
                if i % 25 == 0:
                    act.flush(); aud.flush()
                    el = time.time() - t0
                    print(f"{time.strftime('%T')} prep {i}/{len(todo)} ({el:.0f}s, eta {el / i * (len(todo) - i) / 60:.0f} min)",
                          flush=True)
    act.flush(); aud.flush(); done_f.close()
    print(f"{time.strftime('%T')} prep done: {len(order)} songs, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
