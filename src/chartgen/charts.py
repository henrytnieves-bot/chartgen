"""Parse and write Clone Hero drum charts (.chart and notes.mid), pro-drums aware."""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field
from pathlib import Path

import mido
import numpy as np

from .labels import CHART_CYM_FLAG, PAD_LANE, Pad, pad_from_lane

DIFFS = ["expert", "hard", "medium", "easy"]


# ---------------------------------------------------------------- tempo map
@dataclass
class TempoMap:
    resolution: int
    # (tick, microseconds per quarter note), sorted, first at tick 0
    tempos: list[tuple[int, float]]
    # (tick, numerator, denominator)
    time_sigs: list[tuple[int, int, int]] = field(default_factory=lambda: [(0, 4, 4)])

    def __post_init__(self) -> None:
        if not self.tempos or self.tempos[0][0] != 0:
            self.tempos.insert(0, (0, 500000.0))
        self._ticks = [t for t, _ in self.tempos]
        self._secs = [0.0]
        for (t0, us0), (t1, _) in zip(self.tempos, self.tempos[1:]):
            self._secs.append(self._secs[-1] + (t1 - t0) / self.resolution * us0 / 1e6)

    def tick_to_sec(self, tick: float) -> float:
        i = bisect.bisect_right(self._ticks, tick) - 1
        t0, us = self.tempos[i]
        return self._secs[i] + (tick - t0) / self.resolution * us / 1e6

    def beat_times(self, end_sec: float) -> np.ndarray:
        """Times of every quarter-note beat up to end_sec."""
        out, k = [], 0
        while True:
            s = self.tick_to_sec(k * self.resolution)
            if s > end_sec:
                break
            out.append(s)
            k += 1
        return np.asarray(out)

    def downbeat_times(self, end_sec: float) -> np.ndarray:
        out = []
        sigs = sorted(self.time_sigs)
        for i, (tick, num, den) in enumerate(sigs):
            nxt = sigs[i + 1][0] if i + 1 < len(sigs) else None
            step = self.resolution * num * 4 / den
            t = tick
            while nxt is None or t < nxt:
                s = self.tick_to_sec(t)
                if s > end_sec:
                    break
                out.append(s)
                t += step
        return np.asarray(out)


@dataclass
class DrumChart:
    """Seconds-domain pro-drums notes for one difficulty."""

    times: np.ndarray  # float64 seconds
    pads: np.ndarray  # int8 Pad
    kick2x: np.ndarray  # seconds of Expert+ double-kick notes (not part of Expert)
    tempo: TempoMap
    source: str = ""


# ---------------------------------------------------------------- .chart
_SECTION = re.compile(r"^\[(.+)\]$")


def _read_sections(text: str) -> dict[str, list[str]]:
    sections, cur = {}, None
    for raw in text.splitlines():
        line = raw.strip().lstrip("﻿")
        if not line:
            continue
        m = _SECTION.match(line)
        if m:
            cur = m.group(1)
            sections[cur] = []
        elif line in ("{", "}"):
            continue
        elif cur is not None:
            sections[cur].append(line)
    return sections


def _chart_kv(line: str) -> tuple[str, str]:
    k, _, v = line.partition("=")
    return k.strip(), v.strip()


def parse_dot_chart(path: Path, difficulty: str = "expert") -> DrumChart | None:
    sec = _read_sections(path.read_text(encoding="utf-8", errors="replace"))
    song = dict(_chart_kv(l) for l in sec.get("Song", []))
    res = int(float(song.get("Resolution", 192)))
    tempos, sigs = [], []
    for line in sec.get("SyncTrack", []):
        k, v = _chart_kv(line)
        parts = v.split()
        if parts[0] == "B":
            # B value is BPM * 1000, so us per quarter note = 60e6 / (B / 1000) = 60e9 / B
            tempos.append((int(k), 60e9 / float(parts[1])))
        elif parts[0] == "TS":
            num = int(parts[1])
            den = 2 ** int(parts[2]) if len(parts) > 2 else 4
            sigs.append((int(k), num, den))
    tm =TempoMap(res, sorted(tempos), sorted(sigs) or [(0, 4, 4)])

    track = sec.get(f"{difficulty.capitalize()}Drums")
    if not track:
        return None
    gems: dict[int, set[int]] = {}
    for line in track:
        k, v = _chart_kv(line)
        parts = v.split()
        if parts[0] != "N":
            continue
        gems.setdefault(int(k), set()).add(int(parts[1]))

    offset = float(song.get("Offset", 0) or 0)
    times, pads, k2 = [], [], []
    for tick, notes in sorted(gems.items()):
        t = tm.tick_to_sec(tick) + offset
        for lane in notes:
            if lane == 32:
                k2.append(t)
                continue
            if lane == 5:  # 5-lane green in a 4-lane chart: treat as green
                lane = 4
            if 0 <= lane <= 4:
                cym = lane in CHART_CYM_FLAG and CHART_CYM_FLAG[lane] in notes
                times.append(t)
                pads.append(pad_from_lane(lane, cym))
    return _finish(times, pads, k2, tm, str(path))


# ---------------------------------------------------------------- .mid
_DIFF_BASE = {"expert": 96, "hard": 84, "medium": 72, "easy": 60}
_DIFF_MIX = {"easy": 0, "medium": 1, "hard": 2, "expert": 3}
_MIX_RE = re.compile(r"\[?mix\s+(\d)\s+drums\d(\w*)\]?")
TOM_MARKERS = {110: 2, 111: 3, 112: 4}  # note -> lane it turns into a tom


def parse_mid(path: Path, difficulty: str = "expert", pro_drums: bool = True) -> DrumChart | None:
    mid = mido.MidiFile(str(path), clip=True)
    res = mid.ticks_per_beat
    tempos, sigs = [], []
    drums = None
    for tr in mid.tracks:
        abs_t = 0
        for msg in tr:
            abs_t += msg.time
            if msg.type == "set_tempo":
                tempos.append((abs_t, float(msg.tempo)))
            elif msg.type == "time_signature":
                sigs.append((abs_t, msg.numerator, msg.denominator))
        if tr.name.strip().upper() == "PART DRUMS":
            drums = tr
    tm = TempoMap(res, sorted(set(tempos)), sorted(set(sigs)) or [(0, 4, 4)])
    if drums is None:
        return None

    base = _DIFF_BASE[difficulty]
    gem_notes = set(range(base, base + 5))
    gems: dict[int, set[int]] = {}
    marker_on: dict[int, int] = {}
    marker_spans: dict[int, list[tuple[int, int]]] = {n: [] for n in TOM_MARKERS}
    disco: list[tuple[int, bool]] = [(0, False)]
    abs_t = 0
    for msg in drums:
        abs_t += msg.time
        if msg.type in ("text", "lyrics", "marker"):
            m = _MIX_RE.search(msg.text)
            if m and int(m.group(1)) == _DIFF_MIX[difficulty]:
                disco.append((abs_t, m.group(2) == "d"))
            continue
        if msg.type not in ("note_on", "note_off"):
            continue
        on = msg.type == "note_on" and msg.velocity > 0
        n = msg.note
        if n in TOM_MARKERS:
            if on:
                marker_on[n] = abs_t
            elif n in marker_on:
                marker_spans[n].append((marker_on.pop(n), abs_t))
        elif on and (n in gem_notes or (difficulty == "expert" and n == 95)):
            gems.setdefault(abs_t, set()).add(n)

    def is_tom(lane: int, tick: int) -> bool:
        for n, l in TOM_MARKERS.items():
            if l == lane and any(a <= tick < b for a, b in marker_spans[n]):
                return True
        return False

    disco_ticks = [t for t, _ in disco]

    times, pads, k2 = [], [], []
    for tick, notes in sorted(gems.items()):
        t = tm.tick_to_sec(tick)
        flip = disco[bisect.bisect_right(disco_ticks, tick) - 1][1]
        for n in notes:
            if n == 95:
                k2.append(t)
                continue
            lane = n - base
            if lane == 0:
                pad = Pad.KICK
            else:
                cym = pro_drums and lane >= 2 and not is_tom(lane, tick)
                pad = pad_from_lane(lane, cym)
                if flip:  # disco flip: charted red = hi-hat, charted yellow cymbal = snare
                    if pad == Pad.SNARE:
                        pad = Pad.Y_CYM
                    elif pad == Pad.Y_CYM:
                        pad = Pad.SNARE
            times.append(t)
            pads.append(pad)
    return _finish(times, pads, k2, tm, str(path))


def _finish(times, pads, k2, tm, src) -> DrumChart:
    order = np.argsort(times, kind="stable")
    return DrumChart(
        times=np.asarray(times, dtype=np.float64)[order],
        pads=np.asarray(pads, dtype=np.int8)[order],
        kick2x=np.asarray(sorted(k2), dtype=np.float64),
        tempo=tm,
        source=src,
    )


def load_chart_folder(folder: Path, ini: dict[str, str], difficulty: str = "expert") -> DrumChart | None:
    """Prefer notes.mid (official/RB-style) then notes.chart, like Clone Hero does."""
    files = {p.name.lower(): p for p in folder.iterdir()}
    if "notes.mid" in files:
        # The corpus is filtered to fourLanePro charts, so un-marked Y/B/G gems are cymbals.
        return parse_mid(files["notes.mid"], difficulty, pro_drums=True)
    if "notes.chart" in files:
        return parse_dot_chart(files["notes.chart"], difficulty)
    return None


# ---------------------------------------------------------------- writing
# Drum dynamics (same values as chartgen.post.NORMAL / GHOST / ACCENT).
DYN_NORMAL, DYN_GHOST, DYN_ACCENT = 0, 1, 2


def dyn_note(lane: int, dyn: int) -> int | None:
    """.chart modifier note for a dynamics on `lane` (1 red .. 5): accent = 33 + lane (34..38), ghost = 39 + lane (40..44).
    Source: GuitarGame_ChartFormats .chart Drums page; verified against the corpus (scripts snare_scan_dyn.py). Kick has none."""
    if lane < 1 or dyn == DYN_NORMAL:
        return None
    return 33 + lane if dyn == DYN_ACCENT else 39 + lane


@dataclass
class TickNote:
    tick: int
    pad: Pad
    dyn: int = DYN_NORMAL  # DYN_NORMAL / DYN_GHOST / DYN_ACCENT


def write_dot_chart(
    path: Path,
    meta: dict[str, str],
    resolution: int,
    tempo_events: list[tuple[int, float]],  # (tick, bpm)
    ts_events: list[tuple[int, int, int]],  # (tick, num, den)
    tracks: dict[str, list[TickNote]],  # difficulty -> notes
    kick2x: list[int] | None = None,
    sections: list[tuple[int, str]] | None = None,
) -> None:
    L = ["[Song]", "{"]
    L.append(f'  Name = "{meta.get("name", "Unknown")}"')
    L.append(f'  Artist = "{meta.get("artist", "Unknown")}"')
    L.append(f'  Charter = "{meta.get("charter", "chartgen")}"')
    L.append(f'  Album = "{meta.get("album", "")}"')
    L.append(f"  Resolution = {resolution}")
    L.append("  Offset = 0")
    L.append('  MusicStream = "song.opus"')
    L.append('  DrumStream = "drums.opus"')
    L += ["}", "[SyncTrack]", "{"]
    events = [(t, f"TS {n}" + ("" if d == 4 else f" {int(np.log2(d))}")) for t, n, d in ts_events]
    events += [(t, f"B {int(round(bpm * 1000))}") for t, bpm in tempo_events]
    for t, e in sorted(events, key=lambda x: (x[0], 0 if x[1].startswith("TS") else 1)):
        L.append(f"  {t} = {e}")
    L += ["}", "[Events]", "{"]
    for t, name in sections or []:
        L.append(f'  {t} = E "section {name}"')
    L.append("}")
    for diff in DIFFS:
        notes = tracks.get(diff)
        if not notes:
            continue
        L += [f"[{diff.capitalize()}Drums]", "{"]
        by_tick: dict[int, list[str]] = {}
        for n in sorted(notes, key=lambda n: (n.tick, n.pad)):
            lane = PAD_LANE[n.pad]
            by_tick.setdefault(n.tick, []).append(f"N {lane} 0")
            if n.pad in (Pad.Y_CYM, Pad.B_CYM, Pad.G_CYM):
                by_tick[n.tick].append(f"N {CHART_CYM_FLAG[lane]} 0")
            m = dyn_note(lane, n.dyn)
            if m is not None:
                by_tick[n.tick].append(f"N {m} 0")
        if diff == "expert":
            for t in kick2x or []:
                by_tick.setdefault(t, []).append("N 32 0")
        for t in sorted(by_tick):
            for e in dict.fromkeys(by_tick[t]):
                L.append(f"  {t} = {e}")
        L.append("}")
    path.write_text("\r\n".join(L) + "\r\n", encoding="utf-8")


def write_song_ini(path: Path, meta: dict[str, str | int | float | bool]) -> None:
    lines = ["[song]"]
    for k, v in meta.items():
        if isinstance(v, bool):
            v = "True" if v else "False"
        lines.append(f"{k} = {v}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
