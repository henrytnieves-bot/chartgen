"""Shared helpers for the streams (regular hi-hat / ride) experiments.

Human charts: original chart files (notes.mid / notes.chart from the downloaded .sng), notes as (tick, pad) in the chart's
own resolution; the tempo map gives, for every chart beat k (k*res ticks), its time in the corpus (label-shifted) frame, so
that a tempo.Grid (192 ticks per beat) can be built whose ticks are comparable to the human chart's ticks.
"""
from __future__ import annotations

import os
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, "experiments")
sys.path.insert(0, "experiments/heur_opt")
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2")

from chartgen import config  # noqa: E402
from chartgen.charts import load_chart_folder  # noqa: E402
from chartgen.events import Events, decode  # noqa: E402
from chartgen.labels import Pad  # noqa: E402
from chartgen.post import NORMAL, PNote  # noqa: E402
from chartgen.sng import SngPackage  # noqa: E402
from chartgen.tempo import RES, Grid, quantize  # noqa: E402

POST = Path("/Volumes/maxone/chartgen/post")
OUT = POST / "streams"
CKPT = {"A": "/Volumes/maxone/chartgen/experiments/big_run/v1_best.pt",
        "B": "/Volumes/maxone/chartgen/instruments/ifull/full_s0_infer.pt"}


def atomic_save(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


# ---------------------------------------------------------------- human charts
def sec_to_tick(tm, sec: np.ndarray) -> np.ndarray:
    ticks = np.asarray(tm._ticks)
    secs = np.asarray(tm._secs)
    i = np.clip(np.searchsorted(secs, sec, side="right") - 1, 0, len(ticks) - 1)
    us = np.array([tm.tempos[j][1] for j in i])
    return np.round(ticks[i] + (sec - secs[i]) / (us / 1e6) * tm.resolution).astype(np.int64)


def load_human(md5: str, ref: Events, n_frames: int) -> dict | None:
    """-> dict(res, ticks, pads, knots) or None. knots[k] = corpus-frame time of beat k (k*res chart ticks)."""
    cache = OUT / "human" / f"{md5}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    pkg = SngPackage(config.RAW_DIR / f"{md5}.sng")
    with tempfile.TemporaryDirectory(dir="/Volumes/maxone/chartgen/tmp") as td:
        names = {n for n in pkg.files if Path(n).name.lower() in ("notes.mid", "notes.chart")}
        pkg.extract(td, only=names)
        ch = load_chart_folder(Path(td), pkg.song_ini(), "expert")
        offset = 0.0
        if ch is not None and ch.source.endswith(".chart"):
            import re
            m = re.search(r"Offset\s*=\s*([-\d.]+)", Path(ch.source).read_text(errors="replace"))
            offset = float(m.group(1)) if m else 0.0
    if ch is None or len(ch.times) != len(ref.times):
        return None
    shift = float(np.median(ref.times - ch.times))
    if np.abs(ref.times - ch.times - shift).max() > 1e-3:
        return None
    tm = ch.tempo
    ticks = sec_to_tick(tm, ch.times - offset)
    res = tm.resolution
    nk = 8
    end = n_frames / config.FPS + 5.0
    while tm.tick_to_sec(nk * res) + offset + shift < end:
        nk *= 2
    knots = np.array([tm.tick_to_sec(k * res) + offset + shift for k in range(nk + 1)])
    d = {"res": int(res), "ticks": ticks, "pads": ch.pads.astype(np.int8), "knots": knots, "shift": shift,
         "times": ref.times, "ts": tm.time_sigs}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(d))
    return d


def chart_grid(h: dict) -> Grid:
    """Grid whose tick k*192 is the time of the chart's beat k (chart tempo map, corpus frame)."""
    return Grid(h["knots"], [], [])


def human_to_192(h: dict) -> np.ndarray:
    return np.round(h["ticks"] * (RES / h["res"])).astype(np.int64)


# ---------------------------------------------------------------- model probabilities (shared cache with the other agents)
def probs_for(which: str, md5: str, feats_fn, model_holder: dict) -> np.ndarray:
    p = POST / "probs" / which / f"{md5}.npy"
    if p.exists():
        try:
            return np.load(p).astype(np.float32)
        except Exception:
            pass
    from common import gpu_slot, predict  # noqa: E402
    from chartgen.model import load
    with gpu_slot(lambda m: None):
        if which not in model_holder:
            model_holder[which] = load(CKPT[which], "mps")
        m, ck = model_holder[which]
        pr = predict(m, feats_fn(), "mps")
    atomic_save(p, pr.astype(np.float16))
    return pr.astype(np.float16).astype(np.float32)


def thresholds(which: str) -> np.ndarray:
    import torch
    return np.asarray(torch.load(CKPT[which], map_location="cpu", weights_only=False)["thresholds"], dtype=np.float32)


# ---------------------------------------------------------------- model notes on the chart's grid
def model_notes(probs: np.ndarray, th: np.ndarray, grid: Grid) -> list[PNote]:
    """decode -> quantize on `grid` -> PNotes, with infer.chart_song's ride-with-crash rule."""
    ev = decode(probs, th)
    ticks = quantize(ev.times, ev.pads, grid)
    best: dict = {}
    for tk, tm_, pd, pr in zip(ticks, ev.times, ev.pads, ev.probs):
        k = (int(tk), int(pd))
        if k not in best or pr > best[k].prob:
            best[k] = PNote(int(tk), float(tm_), Pad(int(pd)), float(pr), NORMAL)
    notes = list(best.values())
    crash = {n.tick for n in notes if n.pad == Pad.G_CYM}
    notes = [n for n in notes if not (n.pad == Pad.B_CYM and n.tick in crash)]
    return sorted(notes, key=lambda n: (n.tick, int(n.pad)))


def notes_to_events(notes: list[PNote]) -> Events:
    return Events(np.array([n.time for n in notes], float), np.array([int(n.pad) for n in notes], np.int8),
                  np.array([n.prob for n in notes], float))
