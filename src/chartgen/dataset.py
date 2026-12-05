"""Build training examples from downloaded .sng packages.

For each package: extract -> mix all stems -> Demucs drum stem -> features ->
parse pro-drums chart -> sync check -> save .npz (+ drum stem .opus).
"""

from __future__ import annotations

import json
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from . import audio, config
from .align import check_sync
from .charts import DIFFS, load_chart_folder
from .labels import N_CLASSES, Pad
from .sng import SngPackage

INDEX = config.PROCESSED_DIR / "index.jsonl"
VAL_FROZEN = config.DATA_ROOT / "val_frozen.json"
MAX_SONG_SECONDS = 15 * 60


def _done_md5s() -> set[str]:
    if not INDEX.exists():
        return set()
    return {json.loads(l)["md5"] for l in INDEX.open()}


def process_package(sng_path: Path, chart_meta: dict | None = None, keep_stem: bool = True) -> dict:
    md5 = sng_path.stem
    work = config.DATA_ROOT / "tmp" / md5
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    rec: dict = {"md5": md5, "status": "error"}
    try:
        pkg = SngPackage(sng_path)
        ini = pkg.song_ini()
        rec.update(artist=ini.get("artist"), name=ini.get("name"), charter=ini.get("charter"),
                   delay=ini.get("delay"), groupId=(chart_meta or {}).get("groupId"))
        names = [n for n in pkg.files if Path(n).name.lower() in ("notes.mid", "notes.chart")
                 or Path(n).suffix.lower() in audio.AUDIO_EXT]
        pkg.extract(work, only=set(names))

        charts = {d: load_chart_folder(work, ini, d) for d in DIFFS}
        expert = charts["expert"]
        if expert is None or len(expert.times) < 100:
            rec["status"] = "no_expert_drums"
            return rec

        stems = audio.audio_stems(work)
        rec["stems"] = [s.stem.lower() for s in stems]
        mix_path = audio.mix_to_wav(stems, work / "mix.wav")
        mix = audio.load_audio(mix_path)
        dur = mix.shape[-1] / config.SAMPLE_RATE
        if dur > MAX_SONG_SECONDS:
            # Demucs keeps 4 full-length stereo stems in memory (~6 GB for a 69-min medley); skip such outliers
            rec.update(status="too_long", seconds=round(dur))
            return rec
        sep = audio.separate(mix)
        drums_mono = sep["drums"].mean(0)

        env = audio.onset_envelope(drums_mono)
        rep = check_sync(expert.times, env)
        rec["sync"] = rep.asdict()
        if not rep.ok:
            rec["status"] = "out_of_sync"
            return rec

        feats = audio.features(drums_mono)
        # Labels are stored in raw chart time; the measured offset is applied at load
        # time minus the corpus-median offset (the onset detector's own latency).
        off = 0.0
        end = len(drums_mono) / config.SAMPLE_RATE
        arrays = {
            "feats": feats.astype(np.float16),
            "env": env.astype(np.float16),
            "beats": expert.tempo.beat_times(end) + off,
            "downbeats": expert.tempo.downbeat_times(end) + off,
        }
        for d, ch in charts.items():
            if ch is None:
                continue
            arrays[f"{d}_times"] = ch.times + off
            arrays[f"{d}_pads"] = ch.pads
            if d == "expert":
                arrays["kick2x"] = ch.kick2x + off
        out = config.PROCESSED_DIR / f"{md5}.npz"
        np.savez_compressed(out, **arrays)
        if keep_stem:
            (config.PROCESSED_DIR / "stems").mkdir(exist_ok=True)
            audio.encode(sep["drums"], config.PROCESSED_DIR / "stems" / f"{md5}.opus")
        rec.update(status="ok", frames=int(feats.shape[0]), notes=int(len(expert.times)))
        return rec
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc(limit=3)
        return rec
    finally:
        shutil.rmtree(work, ignore_errors=True)


def build(limit: int | None = None, shard: tuple[int, int] = (0, 1), log=print) -> None:
    """Process every downloaded package not yet in the index.

    shard=(i, n): this process takes every n-th package, so n builds can run side by side.
    A package that was in flight when its process died (e.g. killed for memory) is recorded
    as status "crashed" on the next start instead of being retried forever.
    """
    import os

    from .enchor import load_manifest

    config.ensure_dirs()
    meta = {c["md5"]: c for c in load_manifest()}
    i_sh, n_sh = shard
    inflight = config.DATA_ROOT / "tmp" / f"build_inflight_{i_sh}of{n_sh}"
    inflight.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(INDEX, os.O_WRONLY | os.O_APPEND | os.O_CREAT)

    def write(rec: dict) -> None:  # one write() per line: safe with several appending processes
        os.write(fd, (json.dumps(rec) + "\n").encode())

    if inflight.exists():
        md5 = inflight.read_text().strip()
        if md5 and md5 not in _done_md5s():
            write({"md5": md5, "status": "crashed"})
            log(f"{md5} was in flight when the last build died; marked crashed")
        inflight.unlink()
    done = _done_md5s()
    # shard by md5 (stable), not by list position, which shifts as other shards finish packages
    todo = sorted(p for p in config.RAW_DIR.glob("*.sng") if p.stem not in done and int(p.stem, 16) % n_sh == i_sh)
    if limit:
        todo = todo[:limit]
    for i, p in enumerate(todo):
        t0 = time.time()
        inflight.write_text(p.stem)
        rec = process_package(p, meta.get(p.stem))
        write(rec)
        inflight.unlink()
        s = rec.get("sync", {})
        log(f"[{i + 1}/{len(todo)}] {rec['status']:<16} {rec.get('artist')} - {rec.get('name')} "
            f"hit={s.get('hit_rate', 0):.2f} off={s.get('offset', 0):+.3f}s drift={s.get('drift', 0):.3f} "
            f"({time.time() - t0:.0f}s){'  ' + rec['error'] if 'error' in rec else ''}")
    os.close(fd)


# ---------------------------------------------------------------- torch dataset
def ok_records() -> list[dict]:
    if not INDEX.exists():
        return []
    return [r for r in map(json.loads, INDEX.open()) if r["status"] == "ok"]


def split_records(recs: list[dict], val_frac: float = 0.08, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """Split by song group so no song appears in both train and val.

    If $DATA_ROOT/val_frozen.json exists, its songs (and any other chart of the same song group)
    are the val set and everything else is train, so adding data never reshuffles val.
    """
    if VAL_FROZEN.exists():
        fz = json.loads(VAL_FROZEN.read_text())
        md5s, gids = set(fz["md5"]), {g for g in fz["groupId"] if g is not None}
        is_val = [r["md5"] in md5s or (r.get("groupId") is not None and r.get("groupId") in gids) for r in recs]
        return ([r for r, v in zip(recs, is_val) if not v], [r for r, v in zip(recs, is_val) if v])
    groups = sorted({r.get("groupId") or r["md5"] for r in recs}, key=str)
    rng = np.random.default_rng(seed)
    rng.shuffle(groups)
    val_g = set(groups[: max(1, int(len(groups) * val_frac))])
    tr = [r for r in recs if (r.get("groupId") or r["md5"]) not in val_g]
    va = [r for r in recs if (r.get("groupId") or r["md5"]) in val_g]
    return tr, va


def frame_targets(times: np.ndarray, pads: np.ndarray, kick2x: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Frame targets with +-1 frame 0.5 widening (as in ADTOF) and a loss mask that
    ignores the kick class around Expert+ double-kick notes."""
    y = np.zeros((n, N_CLASSES), dtype=np.float32)
    mask = np.ones((n, N_CLASSES), dtype=np.float32)
    idx = np.round(times * config.FPS).astype(int)
    keep = (idx >= 0) & (idx < n)
    for i, c in zip(idx[keep], pads[keep]):
        for d, v in ((-1, 0.5), (1, 0.5), (0, 1.0)):
            j = i + d
            if 0 <= j < n:
                y[j, c] = max(y[j, c], v)
    for i in np.round(kick2x * config.FPS).astype(int):
        mask[max(0, i - 2): i + 3, Pad.KICK] = 0
    return y, mask


def label_shift(rec: dict, bias: float) -> float:
    """Seconds to add to stored chart times for this song."""
    return float(rec["sync"]["offset"]) - bias


def offset_bias(recs: list[dict]) -> float:
    return float(np.median([r["sync"]["offset"] for r in recs])) if recs else 0.0


def load_example(rec: dict, bias: float) -> dict:
    z = np.load(config.PROCESSED_DIR / f"{rec['md5']}.npz")
    d = {k: z[k] for k in z.files}
    sh = label_shift(rec, bias)
    for k in list(d):
        if k.endswith("_times") or k in ("kick2x", "beats", "downbeats"):
            d[k] = d[k] + sh
    return d


class CropDataset(Dataset):
    """Random fixed-length crops from processed songs (one item = one crop)."""

    def __init__(self, recs: list[dict], bias: float, crop: int = 400, crops_per_song: int = 16,
                 seed: int | None = None):
        self.recs = recs
        self.bias = bias
        self.crop = crop
        self.per = crops_per_song
        self.rng = np.random.default_rng(seed)
        self._cache: dict[str, dict] = {}

    def __len__(self) -> int:
        return len(self.recs) * self.per

    def load(self, rec: dict) -> dict:
        md5 = rec["md5"]
        if md5 not in self._cache:
            d = load_example(rec, self.bias)
            n = d["feats"].shape[0]
            d["y"], d["mask"] = frame_targets(d["expert_times"], d["expert_pads"], d.get("kick2x", np.zeros(0)), n)
            if len(self._cache) > 256:
                self._cache.pop(next(iter(self._cache)))
            self._cache[md5] = d
        return self._cache[md5]

    def __getitem__(self, i: int):
        r = self.recs[i // self.per]
        d = self.load(r)
        n = d["feats"].shape[0]
        s = int(self.rng.integers(0, max(1, n - self.crop)))
        sl = slice(s, s + self.crop)
        x = d["feats"][sl].astype(np.float32)
        y, m = d["y"][sl], d["mask"][sl]
        if x.shape[0] < self.crop:  # pad short songs
            p = self.crop - x.shape[0]
            x = np.pad(x, ((0, p), (0, 0)))
            y = np.pad(y, ((0, p), (0, 0)))
            m = np.pad(m, ((0, p), (0, 0)))
        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)
