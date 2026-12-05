"""Chart Studio core: an expensive one-off per-song preparation (drum separation, model probabilities, beat grid, audio) cached
on disk, then a fast render (~20 ms) of the chart from user parameters, and export to a Clone Hero song folder.

Pipeline = the play-test pipeline of experiments/aws/full/make_v6.py: BS-Roformer-SW drum stem -> 4x w4_widen model ->
decode with per-pad thresholds -> beat-grid quantise -> post-processing stages -> difficulties -> .chart.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .. import audio, config, infer
from ..charts import TickNote, write_dot_chart, write_song_ini
from ..difficulty import reduce
from ..events import decode
from ..labels import Pad
from ..post import GHOST, Ctx, PNote, sort_notes
from ..tempo import RES, build_grid, quantize, track_beats

ROOT = Path(__file__).resolve().parents[3]
DATA = Path(os.environ.get("CHARTGEN_DATA_ROOT") or config.DATA_ROOT)  # $CHARTGEN_DATA, default /Volumes/maxone/chartgen
CACHE = DATA / "studio"
SONGS_DIR = ROOT / "test_charts"
OUT_DIR = SONGS_DIR / "out"
MODEL = Path(os.environ.get("STUDIO_MODEL", ROOT / "models/w4_widen.pt"))  # weights: see README "Model weights"
TH_FILE = Path(os.environ.get("STUDIO_THRESHOLDS", ROOT / "models/w4_thresholds.json"))
SEP_PY = Path(os.environ.get("STUDIO_SEP_PYTHON", DATA / "tools/sepvenv/bin/python"))  # python with audio-separator installed
SEP_SCRIPT = ROOT / "experiments/aws/full/sep_roformer.py"
# "Send to Clone Hero": STUDIO_CH_DIR = the Clone Hero Songs folder; STUDIO_CH_HOST = ssh host it lives on (empty = this machine)
CH_HOST = os.environ.get("STUDIO_CH_HOST", "")
CH_DIR = os.environ.get("STUDIO_CH_DIR", "")
AUDIO_EXT = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus", ".aac")

PADS = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]  # = chartgen.labels order
PAD_LABEL = {"kick": "Kick", "snare": "Snare", "y_cym": "Hi-hat", "b_cym": "Ride", "g_cym": "Crash",
             "y_tom": "High tom", "b_tom": "Mid tom", "g_tom": "Floor tom"}
STAGES = ("crashrun", "ridefix", "snare", "streams", "toms", "play")  # = infer.STAGES
TOGGLES = {"crashrun": "Crash runs", "snare": "Snare cleanup (ghosts, phantom snares)", "streams": "Fill gaps in hi-hat / ride patterns",
           "toms": "One tom at a time in fills", "play": "Playability limits"}


def base_thresholds() -> list[float]:
    return [float(x) for x in json.load(open(TH_FILE))["thresholds_native8_tune60"]]


def default_params() -> dict:
    return {"sensitivity": 0.0, "thresholds": base_thresholds(), "ghost_keep": 0.5, "cym_bias": 0.0,
            "stages": {k: True for k in TOGGLES}}


# ---------------------------------------------------------------- songs
def song_id(path: Path) -> str:
    """Filesystem/URL-safe id. Accents are folded; names with no usable ASCII (e.g. Japanese titles) get a hash suffix so they never
    collapse to an empty or shared id."""
    import hashlib
    import unicodedata
    folded = unicodedata.normalize("NFKD", path.stem).encode("ascii", "ignore").decode().lower()
    slug = re.sub(r"[^a-z0-9]+", "-", folded).strip("-")[:80]
    if len(slug) < max(3, len(path.stem) // 3):  # most of the name was non-ASCII
        slug = (slug + "-" if slug else "song-") + hashlib.sha1(path.name.encode()).hexdigest()[:8]
    return slug


def list_audio() -> dict[str, Path]:
    return {song_id(p): p for p in sorted(SONGS_DIR.iterdir()) if p.is_file() and p.suffix.lower() in AUDIO_EXT}


def guess_meta(path: Path) -> dict:
    meta, _ = infer._tags(path)
    stem = re.sub(r"\s*[\(\[](official|lyric|audio|music video|video|hd|hq|remaster)[^\)\]]*[\)\]]", "", path.stem, flags=re.I).strip()
    if meta.get("artist") in (None, "", "Unknown Artist") and " - " in stem:
        a, t = stem.split(" - ", 1)
        meta["artist"], meta["name"] = a.strip(), t.strip()
    elif meta.get("name") == path.stem:
        meta["name"] = stem
    return {"artist": meta.get("artist") or "Unknown Artist", "title": meta.get("name") or stem}


def song_dir(sid: str) -> Path:
    return CACHE / sid


def is_prepared(sid: str) -> bool:
    return (song_dir(sid) / "ready.json").exists()


def load_saved(sid: str) -> dict:
    f = song_dir(sid) / "settings.json"
    try:
        d = json.load(open(f)) if f.exists() else {}
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def clean_meta(meta, fallback: dict) -> dict:
    meta = meta if isinstance(meta, dict) else {}
    return {k: (str(meta.get(k) or "").strip()[:120] or fallback[k]) for k in ("artist", "title")}


def song_meta(sid: str) -> dict:
    """Saved meta, else the prepared song's guessed meta, else a guess from the file name."""
    src = list_audio().get(sid)
    base = guess_meta(src) if src else {"artist": "Unknown Artist", "title": sid}
    r = song_dir(sid) / "ready.json"
    if r.exists():
        try:
            base = clean_meta(json.load(open(r)).get("meta"), base)
        except (OSError, ValueError):
            pass
    return clean_meta(load_saved(sid).get("meta"), base)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def save_settings(sid: str, params: dict, meta: dict) -> None:
    d = song_dir(sid)
    d.mkdir(parents=True, exist_ok=True)
    _write_json(d / "settings.json", {"params": clean_params(params), "meta": clean_meta(meta, song_meta(sid))})


# ---------------------------------------------------------------- preparation (slow, once per song)
def prepare(sid: str, src: Path, progress=lambda msg: None) -> None:
    import librosa
    import torch

    sys.path.insert(0, str(ROOT / "experiments"))
    sys.path.insert(0, str(ROOT / "experiments/capacity"))
    from common import gpu_slot  # noqa: E402  (experiments/common.py: shared GPU slot locks)
    from size_common import build  # noqa: E402

    d = song_dir(sid)
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    stem = d / "drums.wav"
    if not stem.exists():
        progress("separating drums (BS-Roformer, ~3 min)")
        tmp = d / "drums.tmp.wav"
        r = subprocess.run([str(SEP_PY), str(SEP_SCRIPT), str(src), str(tmp)], cwd=ROOT, capture_output=True, text=True,
                           stdin=subprocess.DEVNULL)
        if r.returncode != 0 or not tmp.exists():
            raise RuntimeError("separation failed: " + (r.stderr or r.stdout)[-800:])
        tmp.rename(stem)
    progress("loading audio")
    mix = audio.load_audio(src)
    dr, _ = librosa.load(stem, sr=config.SAMPLE_RATE, mono=False)
    dr = np.atleast_2d(dr).astype(np.float32)
    if dr.shape[0] == 1:
        dr = np.repeat(dr, 2, 0)
    n = mix.shape[1]
    dr = dr[:, :n] if dr.shape[1] >= n else np.pad(dr, ((0, 0), (0, n - dr.shape[1])))
    progress("drum features + model")
    feats = audio.features(dr.mean(0))
    ck = torch.load(MODEL, map_location="cpu", weights_only=True)
    m = build(float(ck["w"]), False)
    m.load_state_dict(ck["state_dict"])
    with gpu_slot(lambda *a: None):
        probs = m.predict(torch.from_numpy(feats)).numpy().astype(np.float32)
        progress("beat tracking")
        beats, downbeats = track_beats(mix)
    progress("encoding audio")
    audio.encode((mix - dr).astype(np.float32), d / "song.opus")
    audio.encode(dr, d / "drums.opus")
    np.save(d / "probs.npy", probs)
    np.save(d / "feats.npy", feats.astype(np.float16))
    np.save(d / "beats.npy", np.asarray(beats, np.float64))
    np.save(d / "downbeats.npy", np.asarray(downbeats, np.float64))
    meta = guess_meta(src)
    json.dump({"source": str(src), "duration": n / config.SAMPLE_RATE, "frames": len(probs), "model": str(MODEL),
               "separator": "BS-Roformer-SW", "meta": meta, "seconds": round(time.time() - t0)}, open(d / "ready.json", "w"), indent=1)
    progress("ready")


# ---------------------------------------------------------------- render (fast)
class Song:
    def __init__(self, sid: str):
        d = song_dir(sid)
        self.sid, self.dir = sid, d
        self.info = json.load(open(d / "ready.json"))
        self.probs = np.load(d / "probs.npy").astype(np.float32)
        self.feats = np.load(d / "feats.npy").astype(np.float32)
        self.grid = build_grid(np.load(d / "beats.npy"), np.load(d / "downbeats.npy"), self.info["duration"])


_songs: dict[str, Song] = {}
_lock = threading.Lock()


def get_song(sid: str) -> Song:
    with _lock:
        if sid not in _songs:
            if len(_songs) >= 4:
                _songs.pop(next(iter(_songs)))
            _songs[sid] = Song(sid)
        return _songs[sid]


def clean_params(params) -> dict:
    """Coerce client params into the expected shape (anything malformed falls back to the default for that field)."""
    d = default_params()
    p = params if isinstance(params, dict) else {}

    def num(v, default, lo, hi):
        try:
            v = float(v)
        except (TypeError, ValueError):
            return default
        return default if not math.isfinite(v) else min(hi, max(lo, v))

    th = p.get("thresholds")
    if isinstance(th, (list, tuple)) and len(th) == 8:
        d["thresholds"] = [num(v, d["thresholds"][i], 0.0, 1.0) for i, v in enumerate(th)]
    d["sensitivity"] = num(p.get("sensitivity"), 0.0, -0.5, 0.5)
    d["ghost_keep"] = num(p.get("ghost_keep"), d["ghost_keep"], 0.0, 1.0)
    d["cym_bias"] = num(p.get("cym_bias"), 0.0, -20.0, 20.0)
    st = p.get("stages")
    if isinstance(st, dict):
        d["stages"] = {k: bool(st.get(k, True)) for k in TOGGLES}
    return d


def effective_thresholds(params: dict) -> np.ndarray:
    th = np.asarray(params.get("thresholds") or base_thresholds(), np.float32) - float(params.get("sensitivity", 0.0))
    return np.clip(th, 0.02, 0.98).astype(np.float32)


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def cymbal_color(notes: list[PNote], ctx: Ctx, bias: float) -> list[PNote]:
    """bias > 0 moves hi-hats to ride, bias < 0 moves rides to hi-hat: a hit flips when logit(p_ride) - logit(p_hat) + bias crosses
    zero in the bias direction (bias 0 changes nothing). A flip is skipped if the target pad is already on that tick."""
    if not bias:
        return notes
    Y, B = int(Pad.Y_CYM), int(Pad.B_CYM)
    have = {(n.tick, int(n.pad)) for n in notes}
    # a flip is also skipped where the new colour would clash with what is already on that hit: ride under a crash (removed by ridefix)
    # or a cymbal on the lane of a tom on the same tick (lane clash, removed by the playability stage)
    blocked = {B: (int(Pad.G_CYM), int(Pad.B_TOM)), Y: (int(Pad.Y_TOM),)}
    out = []
    for n in notes:
        p = int(n.pad)
        if p in (Y, B):
            d = _logit(ctx.prob_at(n.time, B)) - _logit(ctx.prob_at(n.time, Y)) + bias
            if bias > 0 and p == Y and d > 0 and (n.tick, B) not in have and not any((n.tick, q) in have for q in blocked[B]):
                n = n.with_(pad=Pad.B_CYM, prob=ctx.prob_at(n.time, B))
            elif bias < 0 and p == B and d <= 0 and (n.tick, Y) not in have and not any((n.tick, q) in have for q in blocked[Y]):
                n = n.with_(pad=Pad.Y_CYM, prob=ctx.prob_at(n.time, Y))
        out.append(n)
    return sort_notes(out)


_post_lock = threading.Lock()


def render(song: Song, params: dict) -> tuple[list[PNote], Ctx, dict]:
    params = clean_params(params)
    th = effective_thresholds(params)
    ev = decode(song.probs, th)
    ticks = quantize(ev.times, ev.pads, song.grid)
    ctx = Ctx(probs=song.probs, feats=song.feats, drums_mono=np.zeros(1, np.float32), grid=song.grid, thresholds=th)
    notes = infer.model_pnotes(ev, ticks, ctx)
    on = params.get("stages") or {}
    stages = [s for s in STAGES if s == "ridefix" or on.get(s, True)]
    keep = float(params.get("ghost_keep", 0.5))
    from .. import post_snare as PS

    with _post_lock:  # post_snare.decide is swapped for the ghost-amount rule while this render runs
        orig = PS.decide

        def decide(ft, prm=PS.PARAMS):
            out = orig(ft, prm)
            g = np.flatnonzero(out == GHOST)
            k = int(round(keep * len(g)))
            if k < len(g):  # keep the k most confident ghost snares, drop the rest
                drop = g[np.argsort(-ft["p"][g], kind="stable")[k:]]
                out = out.copy()
                out[drop] = -1
            return out

        PS.decide = decide
        try:
            notes, st = infer.postprocess(notes, ctx, stages=stages, log=lambda *a: None)
        finally:
            PS.decide = orig
    # recolour last, so the cleanup stages see the model's own colours and the dial only changes colours (never the note count)
    notes = cymbal_color(notes, ctx, float(params.get("cym_bias", 0.0)))
    return notes, ctx, {"stages": st, "thresholds": th.tolist()}


def summary(notes: list[PNote], ctx: Ctx, song: Song) -> dict:
    pads = np.array([int(n.pad) for n in notes], int)
    t = ctx.tick_to_sec(np.array([n.tick for n in notes])) if notes else np.zeros(0)
    counts = {PADS[i]: int((pads == i).sum()) for i in range(8)}
    dur = song.info["duration"]
    return {"counts": counts, "total": len(notes), "ghosts": sum(n.dyn == GHOST for n in notes),
            "nps": round(len(notes) / max(dur, 1.0), 2), "difficulty": int(np.clip(round(len(notes) / max(1.0, dur) / 1.6), 0, 6)),
            "notes": [[round(float(a), 3), int(p), int(n.dyn)] for a, p, n in zip(t, pads, notes)]}


# ---------------------------------------------------------------- export
def _clean(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", s).strip()


def export(sid: str, params: dict, meta: dict, send: bool = True) -> dict:
    song = get_song(sid)
    params, meta = clean_params(params), clean_meta(meta, song_meta(sid))
    notes, ctx, info = render(song, params)
    artist, title = _clean(meta["artist"])[:100], _clean(meta["title"])[:100]
    folder = OUT_DIR / f"{artist} - {title} (chartgen studio)"
    folder.mkdir(parents=True, exist_ok=True)
    expert = [TickNote(n.tick, n.pad, dyn=n.dyn) for n in notes]
    tracks = {"expert": expert, **{lvl: reduce(expert, lvl) for lvl in ("hard", "medium", "easy")}}
    m = {"name": f"{title} (studio)", "artist": artist, "album": "", "genre": "", "year": "", "charter": "chartgen"}
    write_dot_chart(folder / "notes.chart", m, RES, song.grid.tempo_events, song.grid.ts_events, tracks)
    for f in ("song.opus", "drums.opus"):
        shutil.copyfile(song.dir / f, folder / f)
    _, art = infer._tags(Path(song.info["source"]))
    if art:
        (folder / ("album.png" if art[:4] == b"\x89PNG" else "album.jpg")).write_bytes(art)
    dur = song.info["duration"]
    write_song_ini(folder / "song.ini", {
        "name": m["name"], "artist": artist, "album": "", "genre": "", "year": "", "charter": "chartgen",
        "song_length": int(dur * 1000), "pro_drums": True, "diff_drums": int(np.clip(round(len(expert) / max(1.0, dur) / 1.6), 0, 6)),
        "diff_drums_real": -1, "preview_start_time": int(dur * 0.35 * 1000), "delay": 0})
    _write_json(folder / "chartgen_params.json", {"params": params, "meta": meta, "thresholds_effective": info["thresholds"]})
    save_settings(sid, params, meta)
    res = {"folder": str(folder), "notes": len(expert), "sent": False}
    if send and not CH_DIR:
        res["message"] = f"Saved to {folder} — set STUDIO_CH_DIR (and STUDIO_CH_HOST for another machine) to copy into Clone Hero."
    elif send:
        where = CH_HOST or "this machine"
        dest = (f"{CH_HOST}:" + CH_DIR.replace(" ", "\\ ") if CH_HOST else CH_DIR) + "/"
        cmd = ["rsync", "-a", "--exclude", "chartgen_params.json", str(folder), dest]
        if CH_HOST:
            cmd[2:2] = ["-e", "ssh -o BatchMode=yes -o ConnectTimeout=10"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=300)
            ok, err = r.returncode == 0, (r.stderr or r.stdout)[-400:]
        except subprocess.TimeoutExpired:
            ok, err = False, f"timed out (is {where} reachable?)"
        res["sent"] = ok
        res["message"] = (f"Copied to Clone Hero on {where}: “{folder.name}”" if ok
                          else f"Saved here, but the copy to {where} failed: {err}")
    return res
