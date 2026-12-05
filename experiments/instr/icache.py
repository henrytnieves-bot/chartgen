"""Loader for the instrument-labelled cache (same layout/API as experiments/common.Corpus).
    c = ICache()                      # /Volumes/maxone/chartgen/instruments/icache
    c.songs, c.train, c.dev (alias c.val); song dicts: md5 (=item:cond), item, start, len, split, expert_times, expert_pads, fine (per hit),
        source ('egmd'|'star'), kit, cond ('sep'|'clean'), seq, ign_times
    c.crop(song, start, L) -> (x [L,84] f32, y [L,8] f32 (targets), mask [L,8] f32), zero padded past the end
    c.random_crops(rng, n, L, songs=None, cond=None, source=None, by='frames') -> torch tensors (x, y, mask)
        by='frames': songs drawn proportional to length (E-GMD performances are short); by='song': uniform like Corpus.
    c.ref(song) -> chartgen.events.Events (chart pads 0..7);  c.ref_fine(song) -> (times, pads, fine names)
"""
import os, pickle, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from chartgen.events import Events  # noqa: E402

PATH = "/Volumes/maxone/chartgen/instruments/icache"


class ICache:
    def __init__(self, path=PATH, mmap=True):
        path = Path(path)
        meta = pickle.load(open(path / "songs.pkl", "rb"))
        self.songs = meta["songs"]; self.meta = meta
        mm = "r" if mmap else None
        self.feats = np.load(path / "feats.npy", mmap_mode=mm)
        self.y2 = np.load(path / "y2.npy", mmap_mode=mm)
        self.mask = np.load(path / "mask.npy", mmap_mode=mm)
        self.train = [s for s in self.songs if s["split"] == "train"]
        self.dev = [s for s in self.songs if s["split"] == "dev"]
        self.val = self.dev

    def select(self, songs=None, cond=None, source=None, split=None):
        songs = self.songs if songs is None else songs
        return [s for s in songs if (cond is None or s["cond"] == cond) and (source is None or s["source"] == source)
                and (split is None or s["split"] == split)]

    def song_feats(self, s):
        return np.asarray(self.feats[s["start"]:s["start"] + s["len"]], dtype=np.float32)

    def crop(self, s, a, L):
        b = min(s["len"], a + L); g0, g1 = s["start"] + a, s["start"] + b
        x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); m = np.zeros((L, 8), np.float32)
        x[:b - a] = self.feats[g0:g1]; y[:b - a] = self.y2[g0:g1] * 0.5; m[:b - a] = self.mask[g0:g1]
        return x, y, m

    def random_crops(self, rng, n, L, songs=None, cond=None, source=None, by="frames"):
        import torch
        songs = self.select(self.train if songs is None else songs, cond, source)
        p = None
        if by == "frames":
            p = np.array([s["len"] for s in songs], np.float64); p /= p.sum()
        xs, ys, ms = [], [], []
        for _ in range(n):
            s = songs[int(rng.choice(len(songs), p=p))]
            a = int(rng.integers(0, max(1, s["len"] - L)))
            x, y, m = self.crop(s, a, L); xs.append(x); ys.append(y); ms.append(m)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))

    def ref(self, s):
        return Events(s["expert_times"], s["expert_pads"].astype(np.int8))

    def ref_fine(self, s):
        return s["expert_times"], s["expert_pads"], s["fine"]
