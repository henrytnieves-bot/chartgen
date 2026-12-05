"""Shared harness for parallel training experiments (not part of the chartgen package).

- Memory-mapped corpus cache (one copy in the OS page cache, shared by every process).
- Same song-disjoint split, offset bias and labels as chartgen.train_sft.
- Fast, exact re-implementation of threshold tuning + scoring (matches train_sft.score).
- `honest_score`: 2-fold cross-tuned thresholds (tune on half the val songs, score the other half),
  because tuning thresholds on the songs you score inflates F1.
- `gpu_slot()`: a cross-process semaphore so at most GPU_SLOTS jobs use MPS at once.
- `save_val_probs` / `load_val_probs`: per-experiment val probabilities for ensembling/decoding work.

Usage:  cd <repo root> && uv run python experiments/<name>/run.py
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from chartgen import config
from chartgen.dataset import frame_targets, label_shift, offset_bias, ok_records, split_records
from chartgen.events import Events, candidates, class_counts, lane_counts, micro_f1, playability_violations, prf, resolve_conflicts
from chartgen.labels import CLASS_NAMES, N_CLASSES

CACHE = Path(os.environ["CHARTGEN_CACHE"]) if os.environ.get("CHARTGEN_CACHE") else config.DATA_ROOT / "cache"
EXP_ROOT = config.DATA_ROOT / "experiments"
THRESH_GRID = np.round(np.arange(0.10, 0.86, 0.05), 2)
GPU_SLOTS = int(os.environ.get("CHARTGEN_GPU_SLOTS", "5"))


# ---------------------------------------------------------------- cache
def build_cache(log=print) -> None:
    """One-time: concatenate feats/env/targets of every ok song into memmappable .npy files."""
    CACHE.mkdir(parents=True, exist_ok=True)
    recs = ok_records()
    tr, va = split_records(recs)
    bias = offset_bias(tr)
    val_md5 = {r["md5"] for r in va}
    songs, n = [], 0
    for r in recs:
        n += int(np.load(config.PROCESSED_DIR / f"{r['md5']}.npz", mmap_mode=None)["env"].shape[0])
    feats = np.lib.format.open_memmap(CACHE / "feats.npy", "w+", np.float16, (n, 84))
    env = np.lib.format.open_memmap(CACHE / "env.npy", "w+", np.float16, (n,))
    y2 = np.lib.format.open_memmap(CACHE / "y2.npy", "w+", np.uint8, (n, N_CLASSES))  # target*2
    mask = np.lib.format.open_memmap(CACHE / "mask.npy", "w+", np.uint8, (n, N_CLASSES))
    o = 0
    for i, r in enumerate(recs):
        z = np.load(config.PROCESSED_DIR / f"{r['md5']}.npz")
        d = {k: z[k] for k in z.files}
        sh = label_shift(r, bias)
        T = d["feats"].shape[0]
        ev = {k: d[k] + sh for k in d if k.endswith("_times") or k in ("kick2x", "beats", "downbeats")}
        y, m = frame_targets(ev["expert_times"], d["expert_pads"], ev.get("kick2x", np.zeros(0)), T)
        feats[o:o + T] = d["feats"]
        env[o:o + T] = d["env"]
        y2[o:o + T] = np.round(y * 2).astype(np.uint8)
        mask[o:o + T] = m.astype(np.uint8)
        song = {"md5": r["md5"], "start": o, "len": T, "split": "val" if r["md5"] in val_md5 else "train",
                "artist": r.get("artist"), "name": r.get("name"), "charter": r.get("charter"),
                "groupId": r.get("groupId")}
        for k, v in ev.items():
            song[k] = v
        for k in d:
            if k.endswith("_pads"):
                song[k] = d[k]
        songs.append(song)
        o += T
        if i % 50 == 0:
            log(f"cache {i}/{len(recs)}")
    for a in (feats, env, y2, mask):
        a.flush()
    with open(CACHE / "songs.pkl", "wb") as f:
        pickle.dump({"songs": songs, "bias": bias, "n_frames": n}, f)
    log(f"cache built: {len(songs)} songs, {n} frames")


class Corpus:
    """Memory-mapped corpus. songs: list of dicts with start/len/split + event arrays (label-shifted)."""

    def __init__(self):
        if not (CACHE / "songs.pkl").exists():
            raise SystemExit("run `uv run python experiments/common.py build` first")
        with open(CACHE / "songs.pkl", "rb") as f:
            meta = pickle.load(f)
        self.songs, self.bias = meta["songs"], meta["bias"]
        self.feats = np.load(CACHE / "feats.npy", mmap_mode="r")
        self.env = np.load(CACHE / "env.npy", mmap_mode="r")
        self.y2 = np.load(CACHE / "y2.npy", mmap_mode="r")
        self.mask = np.load(CACHE / "mask.npy", mmap_mode="r")
        self.train = [s for s in self.songs if s["split"] == "train"]
        self.val = [s for s in self.songs if s["split"] == "val"]

    def song_feats(self, s) -> np.ndarray:
        return np.asarray(self.feats[s["start"]:s["start"] + s["len"]], dtype=np.float32)

    def ref(self, s) -> Events:
        return Events(s["expert_times"], s["expert_pads"].astype(np.int8))

    def crop(self, s, a: int, L: int):
        """(x [L,84] f32, y [L,8] f32, mask [L,8] f32), zero-padded past the song end."""
        b = min(s["len"], a + L)
        g0, g1 = s["start"] + a, s["start"] + b
        x = np.zeros((L, 84), np.float32)
        y = np.zeros((L, N_CLASSES), np.float32)
        m = np.zeros((L, N_CLASSES), np.float32)
        x[: b - a] = self.feats[g0:g1]
        y[: b - a] = self.y2[g0:g1] * 0.5
        m[: b - a] = self.mask[g0:g1]
        return x, y, m

    def random_crops(self, rng: np.random.Generator, n: int, L: int, songs=None):
        songs = songs or self.train
        xs, ys, ms = [], [], []
        for _ in range(n):
            s = songs[int(rng.integers(len(songs)))]
            a = int(rng.integers(0, max(1, s["len"] - L)))
            x, y, m = self.crop(s, a, L)
            xs.append(x); ys.append(y); ms.append(m)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))


# ---------------------------------------------------------------- scoring
def _cand(probs):
    """Candidate peaks (t, c, p) exactly as chartgen.events.decode builds them."""
    t, c = np.nonzero(candidates(probs))
    return t, c, probs[t, c]


def decode_fast(probs, th, resolve=True, cand=None) -> Events:
    t, c, p = cand if cand is not None else _cand(probs)
    th = np.broadcast_to(np.asarray(th, np.float32), (N_CLASSES,))
    k = p >= th[c]
    ev = Events(t[k] / config.FPS, c[k].astype(np.int8), p[k]).sorted()
    return resolve_conflicts(ev) if resolve else ev


def tune_thresholds(preds, grid=THRESH_GRID) -> np.ndarray:
    """preds: list of (probs [T,8], ref Events). Same result as chartgen.train_sft.tune_thresholds."""
    cands = [_cand(p) for p, _ in preds]
    best = np.full(N_CLASSES, 0.5, np.float32)
    for c in range(N_CLASSES):
        scores = []
        for th in grid:
            tp = ne = nr = 0
            for (t, cc, p), (_, ref) in zip(cands, preds):
                k = (cc == c) & (p >= th)
                e = np.sort(t[k] / config.FPS)
                r = ref.times[ref.pads == c]
                from chartgen.events import match_count
                tp += match_count(e, r); ne += len(e); nr += len(r)
            scores.append(prf(tp, ne, nr)[2])
        best[c] = grid[int(np.argmax(scores))]
    return best


def score_events(evs, refs) -> dict:
    cc = np.zeros((N_CLASSES, 3), np.int64)
    lc = np.zeros((5, 3), np.int64)
    viol, n_ev = 0, 0
    vk: dict[str, int] = {}
    for ev, ref in zip(evs, refs):
        cc += class_counts(ev, ref)
        lc += lane_counts(ev, ref)
        pv = playability_violations(ev)
        for k, v in pv.items():
            vk[k] = vk.get(k, 0) + v
        viol += sum(pv.values())
        n_ev += len(ev)
    return {"f1": micro_f1(cc), "lane_f1": micro_f1(lc),
            "per_class": {n: round(prf(*cc[i])[2], 3) for i, n in enumerate(CLASS_NAMES)},
            "violations_per_100": 100 * viol / max(1, n_ev),
            "kick_speed_per_100": 100 * vk.get("kick_speed", 0) / max(1, n_ev),
            "counts": cc.tolist()}


def score(preds, th) -> dict:
    """Identical protocol to chartgen.train_sft.score (thresholds tuned on the same songs = optimistic)."""
    return score_events([decode_fast(p, th) for p, _ in preds], [r for _, r in preds])


def honest_score(preds, tune=tune_thresholds, decoder=None) -> dict:
    """2-fold cross-tuning: thresholds tuned on even-index songs score odd ones and vice versa."""
    decoder = decoder or (lambda p, th: decode_fast(p, th))
    halves = [preds[0::2], preds[1::2]]
    evs, refs = [], []
    for i in (0, 1):
        th = tune(halves[1 - i])
        for p, r in halves[i]:
            evs.append(decoder(p, th)); refs.append(r)
    return score_events(evs, refs)


def full_report(preds) -> dict:
    th = tune_thresholds(preds)
    s = score(preds, th)
    h = honest_score(preds)
    return {"f1": s["f1"], "honest_f1": h["f1"], "lane_f1": s["lane_f1"], "per_class": s["per_class"],
            "violations_per_100": s["violations_per_100"], "kick_speed_per_100": s["kick_speed_per_100"],
            "thresholds": [float(t) for t in th]}


# ---------------------------------------------------------------- model helpers
@torch.no_grad()
def predict(model, feats: np.ndarray, device: str, chunk: int = 6000, overlap: int = 200) -> np.ndarray:
    model.eval()
    T = feats.shape[0]
    out = np.zeros((T, N_CLASSES), np.float32)
    s = 0
    while s < T:
        a, b = max(0, s - overlap), min(T, s + chunk + overlap)
        p = torch.sigmoid(model(torch.from_numpy(feats[a:b]).unsqueeze(0).to(device)))[0].float().cpu().numpy()
        out[s: min(T, s + chunk)] = p[s - a: s - a + min(chunk, T - s)]
        s += chunk
    return out


def val_preds(model, corpus: Corpus, device: str, songs=None, feats_fn=None):
    """[(probs, ref)] for val songs. feats_fn(song)->input array overrides the default features."""
    out = []
    for s in songs or corpus.val:
        x = feats_fn(s) if feats_fn else corpus.song_feats(s)
        out.append((predict(model, x, device), corpus.ref(s)))
    return out


# ---------------------------------------------------------------- results
def exp_dir(name: str) -> Path:
    d = EXP_ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_val_probs(name: str, preds, tag: str = "best") -> Path:
    """Persist val probabilities (float16) so other experiments can ensemble/decode them."""
    p = exp_dir(name) / f"val_probs_{tag}.npz"
    tmp = p.with_name(p.stem + ".tmp.npz")
    np.savez_compressed(tmp, **{f"p{i}": pr.astype(np.float16) for i, (pr, _) in enumerate(preds)})
    tmp.replace(p)
    return p


def load_val_probs(name: str, corpus: Corpus, tag: str = "best"):
    z = np.load(EXP_ROOT / name / f"val_probs_{tag}.npz")
    return [(z[f"p{i}"].astype(np.float32), corpus.ref(s)) for i, s in enumerate(corpus.val)]


def write_result(name: str, result: dict) -> None:
    p = exp_dir(name) / "result.json"
    p.write_text(json.dumps(result, indent=2, default=float))


def logger(name: str):
    f = open(exp_dir(name) / "log.txt", "a", buffering=1)

    def log(msg: str):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        f.write(line + "\n")
    return log


@contextlib.contextmanager
def gpu_slot(log=print):
    """Block until one of GPU_SLOTS slot locks is free; hold it for the duration."""
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        for i in range(GPU_SLOTS):
            f = open(CACHE / f"gpu_slot_{i}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                continue
            if time.time() - t0 > 5:
                log(f"acquired GPU slot {i} after {time.time() - t0:.0f}s")
            try:
                yield i
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        time.sleep(20)


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["build"]:
        build_cache()
