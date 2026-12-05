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
from .post import GHOST, NORMAL, Ctx, PNote, sort_notes
from .tempo import RES, build_grid, quantize, track_beats

STAGES_V3 = ("snare", "streams", "play")  # previous round (baseline for evaluation)
# order matters: add missed cymbals -> ride-under-crash -> ghosts/phantoms -> regular hat/ride patterns -> linear tom fills -> playability
# "crash" (post_crash: recover sub-threshold cymbals) is available but OFF by default: on real recordings it mostly
# added false rides (ENST ride precision 0.592 -> 0.553, F1 -0.002) and it charted a decaying crash as a burst of hits.
# "crashrun" (two-level crash cut-off: near-miss crashes that continue an evenly spaced run of confident crashes) is ON:
# corpus-neutral (+0.0002 F1) and it recovers the run of crashes the user confirmed by ear in "Hook" (4:04-4:11).
STAGES = ("crashrun", "ridefix", "snare", "streams", "toms", "play")


def ride_under_crash(notes: list[PNote], ctx: Ctx | None = None) -> list[PNote]:
    """Stage 'ridefix': a ride and a crash on the same tick is almost never charted (0.3% of green cymbals in 300 human
    charts): the crash replaces the ride. Needed after post_crash, which can add a crash onto a ridden tick."""
    crash_ticks = {n.tick for n in notes if int(n.pad) == int(Pad.G_CYM)}
    return [n for n in notes if not (int(n.pad) == int(Pad.B_CYM) and n.tick in crash_ticks)]


def model_pnotes(ev, ticks, ctx: Ctx) -> list[PNote]:
    """Decoded events + quantised ticks -> PNotes (one per (tick, pad)), with the ride-under-crash rule applied."""
    first: dict[tuple[int, int], float] = {}
    for t, p, tm in zip(ticks, ev.pads, ev.times):
        first.setdefault((int(t), int(p)), float(tm))
    # A ride and a crash on the same tick is almost never charted (0.3% of green cymbals in 300 human charts):
    # the crash replaces the ride on that hit.
    crash_ticks = {k[0] for k in first if k[1] == int(Pad.G_CYM)}
    return sort_notes([PNote(t, tm, Pad(p), ctx.prob_at(tm, p)) for (t, p), tm in first.items()
                       if not (p == int(Pad.B_CYM) and t in crash_ticks)])


def postprocess(notes: list[PNote], ctx: Ctx, stages=STAGES, log=print) -> tuple[list[PNote], dict]:
    """Run the post-processing stages in order. A stage that fails to import or raises is skipped (logged).
    Returns (notes, stats) with per-stage added / removed / ghost counts (added/removed compare (tick, pad) sets)."""
    stats: dict[str, dict] = {}
    for name in stages:
        try:
            before = notes
            if name == "ridefix":
                after = sort_notes(ride_under_crash(list(before), ctx))
            else:
                mod = __import__(f"chartgen.post_{name}", fromlist=["apply"])
                after = sort_notes(mod.apply(list(before), ctx))
        except Exception as e:  # noqa: BLE001 - a broken stage must not kill chart generation
            log(f"post stage '{name}' skipped: {type(e).__name__}: {e}")
            stats[name] = {"skipped": f"{type(e).__name__}: {e}"}
            continue
        kb = {(n.tick, int(n.pad)) for n in before}
        ka = {(n.tick, int(n.pad)) for n in after}
        per_pad = {}
        for k in ka - kb:
            per_pad.setdefault(Pad(k[1]).name, [0, 0])[0] += 1
        for k in kb - ka:
            per_pad.setdefault(Pad(k[1]).name, [0, 0])[1] += 1
        stats[name] = {"added": len(ka - kb), "removed": len(kb - ka),
                       "ghost_marked": sum(n.dyn == GHOST for n in after) - sum(n.dyn == GHOST for n in before),
                       "per_pad_added_removed": per_pad, "notes_after": len(after)}
        notes = after
    return notes, stats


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


def chart_song(src: Path, out_root: Path, ckpt: str | None = "rl.pt", log=print, post: bool = True,
               folder_name: str | None = None, song_name: str | None = None, artist: str | None = None, stats_out: dict | None = None) -> Path:
    meta, art = _tags(src)
    if song_name:
        meta["name"] = song_name
    if artist:
        meta["artist"] = artist
    folder = out_root / (folder_name or _clean(f"{meta['artist']} - {meta['name']}"))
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
        thresholds = np.asarray(ck["thresholds"], np.float32)
    else:
        from .heuristic import heuristic_events

        ev = heuristic_events(drums_mono, feats)
        probs, thresholds = None, None

    log("tracking beats + quantising...")
    beats, downbeats = track_beats(mix)
    end = mix.shape[1] / config.SAMPLE_RATE
    grid = build_grid(beats, downbeats, end)
    ticks = quantize(ev.times, ev.pads, grid)
    ctx = Ctx(probs=probs if probs is not None else np.zeros((len(feats), 8), np.float32), feats=feats,
              drums_mono=drums_mono, grid=grid,
              thresholds=thresholds if thresholds is not None else np.full(8, 0.5, np.float32))
    pnotes = model_pnotes(ev, ticks, ctx)
    stats = {"decoded": len(pnotes)}
    if post and probs is not None:
        pnotes, stats["stages"] = postprocess(pnotes, ctx, log=log)
        for k, v in stats["stages"].items():
            log(f"  post_{k}: " + (v["skipped"] if "skipped" in v else
                f"added {v['added']}, removed {v['removed']}, ghost-marked {v['ghost_marked']}, "
                f"per pad (added, removed) {v['per_pad_added_removed']}"))
    stats["final"] = len(pnotes)
    stats["ghosts"] = sum(n.dyn == GHOST for n in pnotes)
    if stats_out is not None:
        stats_out.update(stats)
    expert = [TickNote(n.tick, n.pad, dyn=n.dyn) for n in pnotes]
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
