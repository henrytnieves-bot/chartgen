"""Shared kit for optimising the heuristic chart generator (pretrained ADTOF + rules, nothing trained).

No torch import: starts fast and stays small. Everything a heuristic may look at is precomputed and
memory-mapped (one copy in the OS page cache for every process).

A heuristic is a function  predict(song) -> Events  that may read ONLY the audio-derived fields
(evaluate() enforces this: it passes song.blind(), an AudioView on which everything else raises):

    song.act      [T, 5] float32  pretrained ADTOF activations at 100 fps: BD, SD, TT, HH, CY(+ride)
    song.feats    [T, 84] float32 ADTOF log-filterbank spectrogram of the drum stem, 100 fps (20 Hz - 20 kHz, 12 bands/oct)
    song.env      [T] float32     spectral-flux onset envelope of the drum stem, 0..1
    song.audio4k  [T*40] float32  drum stem, mono, 4 kHz (frame i starts at sample i*40)
    song.audio_full()             drum stem, mono, 44.1 kHz float32 (decodes opus: ~0.4 s per song, use sparingly)
    song.n_frames, song.seconds
    song.key                      opaque id (AudioView only), for caching your own audio features on disk

Chart-derived fields are for ANALYSIS ONLY and must never be read inside predict():
    song.ref (Events of the human expert chart, aligned to the audio), song.chart (beats, downbeats, kick2x,
    lower difficulties), song.artist / name / charter / md5.

Splits (artist-disjoint, songs longer than 15 min excluded):
    tune_small   150 songs   fast iteration
    tune         ~half of the train songs: fit parameters here
    holdout      the other half: report here, do not fit on it
    holdout_small 200 songs of holdout
    val          the 31 frozen val songs every model is reported on. LOCKED: final verification only.

CLI (multi-process, respects the machine-wide CPU slot limit):
    uv run python experiments/heur_opt/kit.py eval experiments/heur_opt/tracks/foo.py --split holdout --workers 3
    uv run python experiments/heur_opt/kit.py baseline --split tune_small
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from chartgen.events import (Events, class_counts, lane_counts, micro_f1, playability_violations, prf,  # noqa: E402
                             resolve_conflicts)
from chartgen.labels import CLASS_NAMES, N_CLASSES, Pad  # noqa: E402

DATA = Path(os.environ.get("CHARTGEN_DATA", "/Volumes/maxone/chartgen"))
CACHE = DATA / "cache_big"
OUT = DATA / "experiments" / "heur_opt"
FPS, SR4, SPF, SR = 100, 4000, 40, 44100
TOL = 0.05
ADTOF_THRESHOLDS = [0.22, 0.24, 0.32, 0.22, 0.30]  # BD, SD, TT, HH, CY
BD, SD, TT, HH, CY = range(5)
TOMS = [int(Pad.Y_TOM), int(Pad.B_TOM), int(Pad.G_TOM)]
MAX_FRAMES = 90_000  # 15 min
CPU_SLOTS = int(os.environ.get("HEUR_CPU_SLOTS", "8"))

_mm: dict = {}


def _load():
    if not _mm:
        with open(CACHE / "songs.pkl", "rb") as f:
            meta = pickle.load(f)
        _mm["songs"] = meta["songs"]
        _mm["feats"] = np.load(CACHE / "feats.npy", mmap_mode="r")
        _mm["env"] = np.load(CACHE / "env.npy", mmap_mode="r")
        _mm["act"] = np.load(OUT / "act.npy", mmap_mode="r")
        _mm["audio"] = np.load(OUT / "audio4k.npy", mmap_mode="r")
        _mm["done"] = set((OUT / "prep_done.txt").read_text().split())
    return _mm


class Song:
    def __init__(self, rec: dict):
        self._r = rec
        self.md5, self.n_frames, self.seconds = rec["md5"], rec["len"], rec["len"] / FPS
        self.artist, self.name, self.charter = rec.get("artist"), rec.get("name"), rec.get("charter")
        self._c: dict = {}

    def _sl(self, key, mult=1, dtype=np.float32):
        if key not in self._c:
            a = self._r["start"] * mult
            self._c[key] = np.asarray(_load()[key][a:a + self._r["len"] * mult], dtype=dtype)
        return self._c[key]

    # ---- audio-derived: allowed inside predict()
    @property
    def act(self) -> np.ndarray:
        return self._sl("act")

    @property
    def feats(self) -> np.ndarray:
        return self._sl("feats")

    @property
    def env(self) -> np.ndarray:
        return self._sl("env")

    @property
    def audio4k(self) -> np.ndarray:
        return self._sl("audio", SPF)

    def audio_full(self) -> np.ndarray:
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(DATA / "processed" / "stems" / f"{self.md5}.opus"),
               "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
        return np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, dtype=np.float32)

    # ---- chart-derived: analysis only, never inside predict()
    @property
    def ref(self) -> Events:
        return Events(self._r["expert_times"], self._r["expert_pads"].astype(np.int8))

    @property
    def chart(self) -> dict:
        return {k: self._r[k] for k in self._r if k in ("beats", "downbeats", "kick2x") or k.endswith(("_times", "_pads"))}

    def free(self):
        self._c.clear()

    def blind(self) -> "AudioView":
        return AudioView(self)


class AudioView:
    """What predict() receives: the audio-derived fields only. Any chart-derived attribute raises.
    `key` is an opaque per-song id, for caching your own expensive audio features across sweeps ONLY."""
    _ALLOWED = ("act", "feats", "env", "audio4k", "n_frames", "seconds")

    def __init__(self, song: Song):
        object.__setattr__(self, "_s", song)
        object.__setattr__(self, "key", hashlib.md5(("k:" + song.md5).encode()).hexdigest()[:16])

    def __getattr__(self, name):
        if name in AudioView._ALLOWED:
            return getattr(object.__getattribute__(self, "_s"), name)
        raise AttributeError(f"predict() may not read song.{name}: only {AudioView._ALLOWED} + audio_full() + key")

    def audio_full(self) -> np.ndarray:
        return object.__getattribute__(self, "_s").audio_full()

    def blind(self):
        return self


def _h(s: str) -> int:
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def songs(split: str = "tune_small", n: int | None = None) -> list[Song]:
    """Songs of a split (see module docstring). n: take the first n (deterministic order)."""
    m = _load()
    ok = [r for r in m["songs"] if r["md5"] in m["done"]]
    if split == "val":
        if os.environ.get("HEUR_ALLOW_VAL") != "1":
            raise SystemExit("val is locked: it is the final test set. Use tune / holdout. "
                             "(Verification stages set HEUR_ALLOW_VAL=1.)")
        out = [r for r in ok if r["split"] == "val"]
    else:
        tr = [r for r in ok if r["split"] == "train" and r["len"] <= MAX_FRAMES]
        art = lambda r: (r.get("artist") or r["md5"]).strip().lower()
        base = split.split("_")[0]
        if base not in ("tune", "holdout"):
            raise ValueError(f"unknown split {split}")
        out = [r for r in tr if (_h("artist:" + art(r)) % 2 == 0) == (base == "tune")]
        out.sort(key=lambda r: _h("order:" + r["md5"]))  # fixed pseudo-random order
        if split == "tune_small":
            out = out[:150]
        elif split == "holdout_small":
            out = out[:200]
    return [Song(r) for r in (out[:n] if n else out)]


# ---------------------------------------------------------------- peak picking
def peaks(act: np.ndarray, th: float, pre_avg: int = 10, post_avg: int = 1, pre_max: int = 2, post_max: int = 1,
          combine: int = 2, return_strength: bool = False):
    """Onset times (s) from a 1-D activation. Same algorithm and defaults (in frames) as the ADTOF
    NotePeakPickingProcessor that chartgen.heuristic uses: subtract a moving average, keep local
    maxima >= th, merge peaks chained within `combine` frames (keep the strongest).
    return_strength: also return the raw activation at each peak."""
    act = np.asarray(act, np.float32).reshape(-1)
    if pre_avg > 0 or post_avg > 0:
        k = np.ones(pre_avg + 1 + post_avg, np.float32) / (pre_avg + 1 + post_avg)
        proc = np.maximum(0.0, act - np.convolve(np.pad(act, (pre_avg, post_avg), mode="edge"), k, mode="valid"))
    else:
        proc = act
    if pre_max > 0 or post_max > 0:
        pad = np.pad(proc, (pre_max, post_max), mode="edge")
        wmax = np.max(np.stack([pad[i:i + len(proc)] for i in range(pre_max + 1 + post_max)]), axis=0)
        idx = np.nonzero((proc >= wmax) & (proc >= th))[0]
    else:
        idx = np.nonzero(proc >= th)[0]
    if len(idx) and combine > 0:
        grp = np.concatenate([[0], np.cumsum(np.diff(idx) > max(1, combine))])
        best = {}
        for i, g in zip(idx, grp):
            if g not in best or proc[i] > proc[best[g]]:
                best[g] = i
        idx = np.array(sorted(best.values()), dtype=int)
    t = idx / FPS
    return (t, act[idx]) if return_strength else t


# ---------------------------------------------------------------- baseline (= chartgen.heuristic v1)
def tom_pitch(audio: np.ndarray, t: float, sr: int = SR4) -> float:
    """Dominant frequency (60-600 Hz) in the 80 ms after a hit."""
    a = int(t * sr)
    seg = audio[a:a + int(0.08 * sr)]
    if len(seg) < int(0.0116 * sr):
        return 0.0
    n = 8192 if sr > 8000 else 1024
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n))
    f = np.fft.rfftfreq(n, 1 / sr)
    band = (f >= 60) & (f <= 600)
    return float(f[band][np.argmax(spec[band])])


def baseline_predict(song: Song, exact_audio: bool = False) -> Events:
    """The current chartgen.heuristic.heuristic_events, on cached activations.
    exact_audio=True measures tom pitch on the 44.1 kHz stem as v1 does (slow); default uses the 4 kHz copy."""
    act = song.act
    hits = {k: peaks(act[:, k], ADTOF_THRESHOLDS[k]) for k in range(5)}
    times, pads = [], []

    def add(ts, pad):
        times.extend(ts)
        pads.extend([int(pad)] * len(ts))

    add(hits[BD], Pad.KICK)
    add(hits[SD], Pad.SNARE)
    add(hits[HH], Pad.Y_CYM)
    for t in hits[CY]:
        near_cy = np.sum(np.abs(hits[CY] - t) <= 1.0)
        near_hh = np.sum(np.abs(hits[HH] - t) <= 1.0)
        add([t], Pad.B_CYM if near_cy >= 4 and near_hh <= 1 else Pad.G_CYM)
    toms = hits[TT]
    if len(toms):
        au, sr = (song.audio_full(), SR) if exact_audio else (song.audio4k, SR4)
        pitch = np.array([tom_pitch(au, t, sr) for t in toms])
        if len(toms) >= 6 and np.ptp(pitch) > 15:
            lo, hi = np.quantile(pitch, [1 / 3, 2 / 3])
        else:
            lo = hi = np.median(pitch)
        for t, f in zip(toms, pitch):
            add([t], Pad.Y_TOM if f > hi else Pad.G_TOM if f < lo else Pad.B_TOM)
    return finish(times, pads, act)


PAD_ACT = {0: BD, 1: SD, 2: TT, 3: HH, 4: TT, 5: CY, 6: TT, 7: CY}


def finish(times, pads, act: np.ndarray, probs=None, resolve: bool = True) -> Events:
    """Build sorted Events; probs default to the ADTOF activation of each pad's source class (used by
    resolve_conflicts to decide which gem survives a lane clash / >2 hands)."""
    times = np.asarray(times, dtype=np.float64)
    pads = np.asarray(pads, dtype=np.int8)
    if probs is None:
        fr = np.clip(np.round(times * FPS).astype(int), 0, len(act) - 1)
        probs = act[fr, [PAD_ACT[int(p)] for p in pads]] if len(times) else np.zeros(0, np.float32)
    ev = Events(times, pads, np.asarray(probs, np.float32)).sorted()
    return resolve_conflicts(ev) if resolve else ev


# ---------------------------------------------------------------- scoring (official metric: chartgen.events)
def one_tom(ev: Events) -> Events:
    p = ev.pads.copy()
    p[np.isin(p, TOMS)] = TOMS[0]
    return Events(ev.times, p)


def confusion(est: Events, ref: Events, tol: float = TOL) -> np.ndarray:
    """[9, 9] counts, rows = ref class (8 = no ref note: an extra), cols = est class (8 = nothing: a miss).
    Same-class pairs are matched first (exactly the official metric), then the leftovers are paired by
    time alone, so off-diagonal cells are 'right time, wrong pad'."""
    M = np.zeros((N_CLASSES + 1, N_CLASSES + 1), np.int64)
    eo, ro = np.argsort(est.times, kind="stable"), np.argsort(ref.times, kind="stable")
    et, ep, rt, rp = est.times[eo], est.pads[eo], ref.times[ro], ref.pads[ro]
    eu, ru = np.zeros(len(et), bool), np.zeros(len(rt), bool)
    for c in range(N_CLASSES):
        ei, ri = np.nonzero(ep == c)[0], np.nonzero(rp == c)[0]
        i = j = 0
        while i < len(ei) and j < len(ri):
            d = et[ei[i]] - rt[ri[j]]
            if abs(d) <= tol:
                eu[ei[i]] = ru[ri[j]] = True
                M[c, c] += 1
                i += 1; j += 1
            elif d < 0:
                i += 1
            else:
                j += 1
    ei, ri = np.nonzero(~eu)[0], np.nonzero(~ru)[0]
    i = j = 0
    while i < len(ei) and j < len(ri):
        d = et[ei[i]] - rt[ri[j]]
        if abs(d) <= tol:
            M[rp[ri[j]], ep[ei[i]]] += 1
            eu[ei[i]] = ru[ri[j]] = True
            i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    for c in range(N_CLASSES):
        M[8, c] += int(np.sum(~eu & (ep == c)))
        M[c, 8] += int(np.sum(~ru & (rp == c)))
    return M


def song_stats(est: Events, ref: Events) -> dict:
    pv = playability_violations(est)
    return {"cc": class_counts(est, ref), "lc": lane_counts(est, ref), "oc": class_counts(one_tom(est), one_tom(ref)),
            "conf": confusion(est, ref), "viol": pv, "n": len(est)}


def aggregate(stats: list[dict], md5s: list[str] | None = None) -> dict:
    cc = sum(s["cc"] for s in stats)
    lc = sum(s["lc"] for s in stats)
    oc = sum(s["oc"] for s in stats)
    n = max(1, sum(s["n"] for s in stats))
    viol: dict[str, int] = {}
    for s in stats:
        for k, v in s["viol"].items():
            viol[k] = viol.get(k, 0) + v
    per = {}
    for i, name in enumerate(CLASS_NAMES):
        p, r, f = prf(*cc[i])
        per[name] = {"p": round(p, 4), "r": round(r, 4), "f1": round(f, 4), "tp": int(cc[i][0]),
                     "n_est": int(cc[i][1]), "n_ref": int(cc[i][2])}
    song_f1 = [micro_f1(s["cc"]) for s in stats]
    res = {"f1": round(micro_f1(cc), 5), "one_tom_f1": round(micro_f1(oc), 5), "lane_f1": round(micro_f1(lc), 5),
           "macro_song_f1": round(float(np.mean(song_f1)), 5), "n_songs": len(stats), "per_class": per,
           "violations_per_100": {k: round(100 * v / n, 3) for k, v in viol.items()},
           "confusion_rows_ref_cols_est": sum(s["conf"] for s in stats).tolist(),
           "confusion_labels": CLASS_NAMES + ["none"]}
    if md5s:
        res["per_song_f1"] = {m: round(f, 4) for m, f in zip(md5s, song_f1)}
    return res


def summary(res: dict) -> str:
    pc = res["per_class"]
    return (f"f1 {res['f1']:.4f}  one_tom {res['one_tom_f1']:.4f}  lane {res['lane_f1']:.4f}  "
            f"macro_song {res['macro_song_f1']:.4f}  n={res['n_songs']}\n  "
            + "  ".join(f"{k} {v['f1']:.3f} (p{v['p']:.2f} r{v['r']:.2f})" for k, v in pc.items())
            + f"\n  viol/100 {res['violations_per_100']}")


# ---------------------------------------------------------------- evaluation
_slot_depth = 0


@contextlib.contextmanager
def cpu_slots(want: int = 1):
    """Machine-wide limit on concurrent heavy processes (16 GB Mac shared by many agents). Blocks until at
    least one slot is free, takes up to `want`; yields how many it got. Wrap any long loop over songs in it.
    Re-entrant: inside a held slot (e.g. kit.evaluate called within your own `with kit.cpu_slots(1)`) it
    takes nothing more."""
    global _slot_depth
    if _slot_depth > 0:
        _slot_depth += 1
        try:
            yield 1
        finally:
            _slot_depth -= 1
        return
    d = OUT / "locks"
    d.mkdir(parents=True, exist_ok=True)
    held = []
    while not held:
        for i in range(CPU_SLOTS):
            f = open(d / f"cpu_{i}.lock", "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                held.append(f)
                if len(held) >= want:
                    break
            except BlockingIOError:
                f.close()
        if not held:
            time.sleep(3)
    _slot_depth = 1
    try:
        yield len(held)
    finally:
        _slot_depth = 0
        for f in held:
            fcntl.flock(f, fcntl.LOCK_UN)
            f.close()


def evaluate(predict, song_list: list[Song], per_song: bool = False, slot: bool = True) -> dict:
    """Single-process: run predict on every song and score. For sweeps, cache whatever is expensive yourself."""
    with (cpu_slots(1) if slot else contextlib.nullcontext()):
        stats = []
        for s in song_list:
            stats.append(song_stats(predict(s.blind()), s.ref))
            s.free()
    return aggregate(stats, [s.md5 for s in song_list] if per_song else None)


def _load_fn(path: str, fn: str):
    spec = importlib.util.spec_from_file_location("heur_track_" + hashlib.md5(path.encode()).hexdigest()[:8], path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, fn)


def _worker(args):
    path, fn, split, idx = args
    f = _load_fn(path, fn) if path else baseline_predict
    sl = songs(split)
    out = []
    for i in idx:
        out.append((i, song_stats(f(sl[i].blind()), sl[i].ref)))
        sl[i].free()
    return out


def evaluate_file(path: str | None, fn: str = "predict", split: str = "tune_small", n: int | None = None,
                  workers: int = 3, per_song: bool = False) -> dict:
    """Multi-process evaluation of `fn` defined at top level of the file `path` (None = baseline)."""
    from multiprocessing import get_context
    sl = songs(split, n)
    with cpu_slots(workers) as k:
        if k == 1:
            res = _worker((path, fn, split, list(range(len(sl)))))
        else:
            chunks = [list(range(i, len(sl)))[::k] for i in range(k)]
            with get_context("spawn").Pool(k) as pool:
                res = [x for part in pool.map(_worker, [(path, fn, split, c) for c in chunks]) for x in part]
    res.sort(key=lambda x: x[0])
    return aggregate([s for _, s in res], [s.md5 for s in sl] if per_song else None)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "baseline"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--fn", default="predict")
    ap.add_argument("--split", default="tune_small")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--json", default=None, help="write the full result (incl. confusion, per-song F1) here")
    a = ap.parse_args()
    t0 = time.time()
    r = evaluate_file(os.path.abspath(a.path) if a.cmd == "eval" else None, a.fn, a.split, a.n, a.workers, per_song=bool(a.json))
    print(f"{a.path or 'baseline'} on {a.split}: {summary(r)}\n  ({time.time() - t0:.0f}s)")
    if a.json:
        Path(a.json).write_text(json.dumps(r, indent=1))
