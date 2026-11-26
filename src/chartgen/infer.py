"""mp3 -> playable Clone Hero song folder (notes.chart, song.ini, song.ogg, drums.ogg)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from . import audio, config
from .charts import TickNote, write_dot_chart, write_song_ini
from .difficulty import reduce
from .events import decode
from .labels import Pad
from .tempo import RES, build_grid, quantize, track_beats


def _tags(path: Path) -> tuple[dict[str, str], bytes | None]:
    meta = {"name": path.stem, "artist": "Unknown Artist", "album": "", "genre": "", "year": ""}
    art = None
    try:
        import mutagen

        f = mutagen.File(path, easy=True)
        if f is not None and f.tags:
            for k, ours in (("title", "name"), ("artist", "artist"), ("album", "album"), ("genre", "genre"), ("date", "year")):
                if f.tags.get(k):
                    meta[ours] = str(f.tags[k][0])
        raw = mutagen.File(path)
        for k in getattr(raw, "tags", {}) or {}:
            if str(k).startswith("APIC"):
                art = raw.tags[k].data
                break
    except Exception:
        pass
    meta["year"] = meta["year"][:4]
    return meta, art


def _clean(s: str) -> str:
    return re.sub(r'[\\/:*?"<>|]', "_", s).strip()


def chart_song(src: Path, out_root: Path, ckpt: str | None = "rl.pt", log=print) -> Path:
    meta, art = _tags(src)
    folder = out_root / _clean(f"{meta['artist']} - {meta['name']}")
    folder.mkdir(parents=True, exist_ok=True)

    log("decoding + separating (Demucs)...")
    mix = audio.load_audio(src)
    stems = audio.separate(mix)
    drums = stems["drums"]
    drums_mono = drums.mean(0)
    feats = audio.features(drums_mono)

    log("transcribing drums...")
    if ckpt:
        from .model import load

        model, ck = load(ckpt, audio.best_device())
        probs = model.predict(torch.from_numpy(feats)).numpy()
        # Training labels were per-song offset-corrected to the corpus-median sync, i.e.
        # where human charters place notes, so predictions are already in chart time.
        ev = decode(probs, ck["thresholds"])
    else:
        from .heuristic import heuristic_events

        ev = heuristic_events(drums_mono, feats)

    log("tracking beats + quantising...")
    beats, downbeats = track_beats(mix)
    end = mix.shape[1] / config.SAMPLE_RATE
    grid = build_grid(beats, downbeats, end)
    ticks = quantize(ev.times, ev.pads, grid)
    expert = list({(int(t), int(p)): TickNote(int(t), Pad(int(p))) for t, p in zip(ticks, ev.pads)}.values())
    tracks = {"expert": expert, **{lvl: reduce(expert, lvl) for lvl in ("hard", "medium", "easy")}}

    write_dot_chart(folder / "notes.chart", {**meta, "charter": "chartgen"}, RES, grid.tempo_events,
                    grid.ts_events, tracks)
    backing = sum(v for k, v in stems.items() if k != "drums")
    audio.encode(backing, folder / "song.opus")
    audio.encode(drums, folder / "drums.opus")
    if art:
        (folder / ("album.png" if art[:4] == b"\x89PNG" else "album.jpg")).write_bytes(art)
    nps = len(expert) / max(1.0, end)
    write_song_ini(folder / "song.ini", {
        "name": meta["name"], "artist": meta["artist"], "album": meta["album"], "genre": meta["genre"],
        "year": meta["year"], "charter": "chartgen", "song_length": int(end * 1000),
        "pro_drums": True, "diff_drums": int(np.clip(round(nps / 1.6), 0, 6)),
        "diff_drums_real": -1, "preview_start_time": int(end * 0.35 * 1000), "delay": 0,
    })
    counts = {lvl: len(n) for lvl, n in tracks.items()}
    log(f"wrote {folder} ({counts})")
    return folder
