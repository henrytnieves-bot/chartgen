"""Label-cleanup rules (A, B, C of increasing reach) + builder of relabelled frame-target arrays.

Constants come from chart statistics of the 2,193 TRAIN songs (not from MDB):
  X = 2.0 s   isolated: ~ the 95th percentile of consecutive blue/green-cymbal gaps is 2.5 s, 90th is 1.1 s
  G = 1.1 s   phrase-start gap (90th percentile of consecutive blue/green-cymbal gaps)
  KICK_TOL = 0.04 s, FOLLOW = 1.5 s with >= 2 hi-hat/blue-cymbal notes after the accent
  stream = 3+ consecutive blue-cymbal notes each <= 0.6 s apart (0.6 s ~ 80th percentile gap); song has "no ride" if
  it has fewer than 8 notes in such streams.
Usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big uv run python experiments/instr/relabel_rules.py
"""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "experiments")
from chartgen.dataset import frame_targets

OUT = Path("/Volumes/maxone/chartgen/instruments/relabel")
X, G, KICK_TOL, FOLLOW, STREAM_GAP, MIN_STREAM = 2.0, 1.1, 0.04, 1.5, 0.6, 8
B, G_ = 5, 7


def rule_A(t, p):
    p = p.copy()
    idx = np.nonzero(np.isin(p, [B, G_]))[0]
    if len(idx) == 0:
        return p
    tt = t[idx]
    d = np.diff(tt)
    nr = np.minimum(np.r_[9e9, d], np.r_[d, 9e9])
    mv = idx[(p[idx] == B) & (nr > X)]
    p[mv] = G_
    return p


def rule_B(t, p):
    p0 = p
    p = rule_A(t, p)
    idx = np.nonzero(np.isin(p0, [B, G_]))[0]  # gaps measured on original charts
    if len(idx) == 0:
        return p
    tt = t[idx]
    prev = np.r_[9e9, np.diff(tt)]
    kick = np.sort(t[p0 == 0])
    follow = np.sort(t[np.isin(p0, [3, B])])
    for j, i in enumerate(idx):
        if p[i] != B or prev[j] < G:
            continue
        k = np.searchsorted(kick, t[i] - KICK_TOL)
        if not (k < len(kick) and kick[k] <= t[i] + KICK_TOL):
            continue
        a = np.searchsorted(follow, t[i] + 1e-3, "left")
        b = np.searchsorted(follow, t[i] + FOLLOW, "right")
        if b - a >= 2:
            p[i] = G_
    return p


def has_blue_streams(t, p):
    tt = t[p == B]
    if len(tt) < 3:
        return False
    close = np.diff(tt) <= STREAM_GAP
    n_in = 0; run = 0
    for c in np.r_[close, False]:
        if c:
            run += 1
        else:
            if run >= 2:
                n_in += run + 1
            run = 0
    return n_in >= MIN_STREAM


def rule_C(t, p):
    q = rule_B(t, p)
    if not has_blue_streams(t, p):
        q = np.where(q == B, G_, q)
    return q.astype(p.dtype)


RULES = {"A": rule_A, "B": rule_B, "C": rule_C}


def relabel(rule, s):
    return RULES[rule](s["expert_times"], s["expert_pads"])


def build(log=print):
    from common import Corpus, CACHE
    c = Corpus()
    OUT.mkdir(parents=True, exist_ok=True)
    # sanity: frame_targets reproduces the cache for an untouched song
    s = c.train[3]
    y, _ = frame_targets(s["expert_times"], s["expert_pads"], s["kick2x"], s["len"])
    assert np.array_equal(np.round(y * 2).astype(np.uint8), c.y2[s["start"]:s["start"] + s["len"]]), "rebuild mismatch"
    stats = {}
    for r in RULES:
        dst = OUT / f"y2_{r}.npy"
        shutil.copyfile(CACHE / "y2.npy", dst)
        y2 = np.load(dst, mmap_mode="r+")
        moved = {"train": 0, "val": 0}; songs = {"train": 0, "val": 0}; tot_b = 0; tot_cym = 0
        for s in c.songs:
            p = s["expert_pads"]
            q = relabel(r, s)
            ch = int((q != p).sum())
            if s["split"] == "train":
                tot_b += int((p == B).sum()); tot_cym += int(np.isin(p, [B, G_]).sum())
            if ch:
                moved[s["split"]] += ch; songs[s["split"]] += 1
                y, _ = frame_targets(s["expert_times"], q, s["kick2x"], s["len"])
                y2[s["start"]:s["start"] + s["len"]] = np.round(y * 2).astype(np.uint8)
        y2.flush()
        stats[r] = {"notes_moved_train": moved["train"], "songs_changed_train": songs["train"],
                    "notes_moved_val": moved["val"], "songs_changed_val": songs["val"],
                    "train_blue_cym_total": tot_b, "train_blue_green_cym_total": tot_cym,
                    "n_train_songs": len(c.train), "n_val_songs": len(c.val)}
        log(f"{r}: {stats[r]}")
    (OUT / "rule_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    build()
