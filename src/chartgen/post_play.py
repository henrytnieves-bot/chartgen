"""Playability stage: make an Expert drum chart physically playable by one drummer (two hands, one kick pedal).

    apply(notes, ctx) -> notes     pure, deterministic, idempotent-ish; leaves an already playable chart unchanged.

Constraints (limits calibrated on 150 human Expert charts, see experiments/post/play_calibrate.py; LIMITS below):
  dup         the same pad twice on one tick                                     (drop the weaker)
  lane_clash  tom + cymbal of one lane on one tick (cannot be charted)           (drop the weaker)
  three_hands more than two distinct hand pads on one tick                       (drop the weakest until two remain)
  debris      two different pads a few ms apart on DIFFERENT ticks               (merge onto one tick if that is a legal
                                                                                 chord, else drop the weaker)
  kick_speed  two kicks closer than a single pedal can play                      (drop the weaker)
  hand_speed  a hand asked to play again faster than a human hand can, under a   (drop the weakest of the two events
              least-recently-used two-hand sticking model (a chord uses both)     involved)
  hand_total  two hand events (alternating hands, best case) closer than total_ms
  hand_burst  more strokes in one second than one hand can sustain               (drop the weakest in the window)
Times are the chart's own grid times (ctx.tick_to_sec(tick)), so the check is about the chart as written and played,
not about the jitter of the decoded onsets.
"""

from __future__ import annotations

import numpy as np

from .labels import PAD_LANE, Pad
from .tempo import RES
from .post import GHOST, ACCENT, PNote, sort_notes

# Calibrated on human charts (see report); milliseconds / counts.
LIMITS = {
    "debris_ms": 25.0,  # different pads on different ticks closer than this
    "kick_ms": 55.0,  # single pedal: two kicks closer than this
    "hand_ms": 65.0,  # per-hand re-strike gap under the LRU sticking model
    "total_ms": 30.0,  # two hand events (any hands) closer than this are neither a flam nor playable as separate strokes
    "burst_n": 13,  # more than this many strokes per hand inside burst_s is too many
    "burst_s": 1.0,
}

_KICK = int(Pad.KICK)
_ROLE_BONUS = {int(Pad.KICK): 0.5, int(Pad.SNARE): 0.5, int(Pad.G_CYM): 0.3}


def keep_score(n: PNote) -> float:
    """Higher = more worth keeping. Backbone (kick / snare) and crashes beat extra toms and hi-hat / ride notes;
    ghost notes are cheap, accents dear."""
    s = float(n.prob) + _ROLE_BONUS.get(int(n.pad), 0.0)
    if n.dyn == GHOST:
        s *= 0.5
    elif n.dyn == ACCENT:
        s += 0.1
    # tie-break towards the stronger metrical position (downbeat > beat > eighth > sixteenth): thinned runs stay regular
    r = n.tick % RES
    s += 0.04 if r == 0 else 0.03 if r % (RES // 2) == 0 else 0.02 if r % (RES // 4) == 0 else 0.01 if r % (RES // 8) == 0 else 0.0
    return s


def _times(notes: list[PNote], ctx) -> np.ndarray:
    if not notes:
        return np.zeros(0)
    return np.asarray(ctx.tick_to_sec(np.array([n.tick for n in notes])), dtype=np.float64)


def hand_events(notes: list[PNote], t: np.ndarray):
    """Tick groups that contain at least one hand pad, with a least-recently-used two-hand sticking model: a single
    note goes to the hand that has rested longest, a chord uses both. Returns (ticks, times, note indices per event,
    gap in seconds since the hand(s) last struck (inf for the first stroke; for a chord the shorter of the two),
    hand (0/1, or 2 for a chord), previous event index of the limiting hand)."""
    by: dict[int, list[int]] = {}
    for i, n in enumerate(notes):
        if int(n.pad) != _KICK:
            by.setdefault(n.tick, []).append(i)
    ticks = sorted(by)
    last = [-1e9, -1e9]  # last strike time of hand 0 / 1
    last_ev = [-1, -1]
    ev_idx, ev_t, ev_gap, ev_hand, ev_prev = [], [], [], [], []
    for e, tk in enumerate(ticks):
        idx = by[tk]
        tt = t[idx[0]]
        pads = {int(notes[i].pad) for i in idx}
        if len(pads) >= 2:
            h = 0 if last[0] >= last[1] else 1  # the hand struck most recently limits the gap
            gap = tt - last[h]
            prev = last_ev[h]
            last = [tt, tt]
            last_ev = [e, e]
            hand = 2
        else:
            h = 0 if last[0] <= last[1] else 1  # the more rested hand (ties: hand 0)
            gap = tt - last[h]
            prev = last_ev[h]
            last[h] = tt
            last_ev[h] = e
            hand = h
        ev_idx.append(idx); ev_t.append(tt); ev_gap.append(gap if gap < 1e8 else np.inf); ev_hand.append(hand)
        ev_prev.append(prev)
    return ticks, np.asarray(ev_t), ev_idx, np.asarray(ev_gap), np.asarray(ev_hand), ev_prev


def measures(notes: list[PNote], t: np.ndarray) -> dict:
    """Raw quantities the limits apply to (also used for calibration). All times in seconds."""
    out: dict = {}
    pads = np.array([int(n.pad) for n in notes], int)
    k = np.sort(t[pads == _KICK])
    out["kick_gaps"] = np.diff(k)
    _, et, eidx, egap, ehand, _ = hand_events(notes, t)
    out["hand_gaps"] = egap[np.isfinite(egap)]
    out["event_gaps"] = np.diff(et)
    hp: dict[int, set] = {}
    for n in notes:
        if int(n.pad) != _KICK:
            hp.setdefault(n.tick, set()).add(int(n.pad))
    out["hands_per_tick"] = np.array([len(v) for v in hp.values()], int)
    strokes = _strokes(et, ehand)
    out["burst"] = np.array([_max_in_window(np.asarray(s), LIMITS["burst_s"]) for s in strokes])
    return out


def _strokes(et, ehand):
    strokes = [[], []]
    for tt, h in zip(et, ehand):
        if h == 2:
            strokes[0].append(tt); strokes[1].append(tt)
        else:
            strokes[int(h)].append(tt)
    return strokes


def _max_in_window(ts: np.ndarray, w: float) -> int:
    if len(ts) == 0:
        return 0
    j = np.searchsorted(ts, ts + w, side="left")
    return int((j - np.arange(len(ts))).max())


# ------------------------------------------------------------------ violation finders: each returns a list of
# (time, candidate note indices) ; the repair picks a victim among the candidates.
def _by_tick(notes):
    d: dict[int, list[int]] = {}
    for i, n in enumerate(notes):
        d.setdefault(n.tick, []).append(i)
    return d


def _v_tick_local(notes, by):
    """dup / lane_clash / three_hands: returns [(kind, candidates)]."""
    out = []
    for tk, idx in by.items():
        if len(idx) < 2:
            continue
        seen: dict[int, list[int]] = {}
        for i in idx:
            seen.setdefault(int(notes[i].pad), []).append(i)
        for ii in seen.values():
            if len(ii) > 1:
                out.append(("dup", ii))
        hands = [i for i in idx if int(notes[i].pad) != _KICK]
        lanes: dict[int, list[int]] = {}
        for i in hands:
            lanes.setdefault(PAD_LANE[Pad(int(notes[i].pad))], []).append(i)
        for ii in lanes.values():
            if len(ii) > 1 and len({int(notes[i].pad) for i in ii}) > 1:
                out.append(("lane_clash", ii))
        if len({int(notes[i].pad) for i in hands}) > 2:
            out.append(("three_hands", hands))
    return out


def _v_debris(notes, t, by, lim):
    ticks = sorted(by)
    out = []
    for a, b in zip(ticks[:-1], ticks[1:]):
        ia, ib = by[a], by[b]
        if (t[ib[0]] - t[ia[0]]) * 1000.0 >= lim:
            continue
        pa = {int(notes[i].pad) for i in ia}
        pb = {int(notes[i].pad) for i in ib}
        if pa == pb and len(pa) == 1:
            continue  # same pad twice: hand / kick speed decides
        pairs = [(i, j) for i in ia for j in ib if notes[i].pad != notes[j].pad]
        if pairs:
            out.append((t[ia[0]], pairs))
    return out


def _legal_merge(notes, mover, dest_idx):
    """May note `mover` join the tick group dest_idx (list of note indices) as a chord?"""
    pad = int(notes[mover].pad)
    if any(int(notes[j].pad) == pad for j in dest_idx):
        return False
    if pad == _KICK:
        return True
    hands = {int(notes[j].pad) for j in dest_idx if int(notes[j].pad) != _KICK}
    if len(hands) >= 2:
        return False
    lane = PAD_LANE[Pad(pad)]
    return all(PAD_LANE[Pad(h)] != lane for h in hands)


def _violation_counts(notes: list[PNote], t: np.ndarray, lim: dict) -> dict[str, int]:
    """Violations by constraint (one count per offending event / pair; the same notion apply() repairs)."""
    by = _by_tick(notes)
    v = {"dup": 0, "lane_clash": 0, "three_hands": 0, "debris": 0, "kick_speed": 0, "hand_speed": 0, "hand_total": 0, "hand_burst": 0}
    for kind, _ in _v_tick_local(notes, by):
        v[kind] += 1
    v["debris"] = len(_v_debris(notes, t, by, lim["debris_ms"]))
    v["kick_speed"] = len(_v_kick(notes, t, lim["kick_ms"]))
    v["hand_speed"] = len(_v_hand(notes, t, lim["hand_ms"]))
    v["hand_total"] = len(_v_total(notes, t, lim["total_ms"]))
    v["hand_burst"] = len(_v_burst(notes, t, lim["burst_n"], lim["burst_s"]))
    return v


def _v_kick(notes, t, lim):
    ks = sorted((i for i, n in enumerate(notes) if int(n.pad) == _KICK), key=lambda i: (t[i], i))
    return [(t[a], [a, b]) for a, b in zip(ks[:-1], ks[1:]) if (t[b] - t[a]) * 1000.0 < lim and notes[a].tick != notes[b].tick]


def _v_hand(notes, t, lim):
    _, et, eidx, egap, ehand, eprev = hand_events(notes, t)
    out = []
    for e in np.flatnonzero(egap * 1000.0 < lim):
        out.append((et[e], list(eidx[e]) + (list(eidx[eprev[e]]) if eprev[e] >= 0 else [])))
    return out


def _v_total(notes, t, lim):
    _, et, eidx, egap, ehand, _ = hand_events(notes, t)
    return [(et[e], list(eidx[e]) + list(eidx[e - 1])) for e in range(1, len(et)) if (et[e] - et[e - 1]) * 1000.0 < lim]


def _v_burst(notes, t, nmax, w):
    _, et, eidx, egap, ehand, _ = hand_events(notes, t)
    out = []
    for h in (0, 1):
        ev = [e for e in range(len(et)) if ehand[e] == 2 or ehand[e] == h]
        ts = et[ev]
        if len(ts) <= nmax:
            continue
        j = np.searchsorted(ts, ts + w, side="left")
        cnt = j - np.arange(len(ts))
        for a in np.flatnonzero(cnt > nmax):
            cand = [i for e in ev[a:j[a]] for i in eidx[e]]
            out.append((ts[a], cand))
    return out


def _victim(notes, cand):
    return min(cand, key=lambda i: (keep_score(notes[i]), -notes[i].tick, -i))  # ties: drop the later note


def _first_separated(viols, sep):
    """Violations in time order, keeping those at least `sep` seconds after the previously kept one."""
    out, last = [], -1e18
    for v in sorted(viols, key=lambda v: v[0]):
        if v[0] - last >= sep:
            out.append(v); last = v[0]
    return out


def apply(notes: list[PNote], ctx, limits: dict | None = None, stats: dict | None = None) -> list[PNote]:
    """Repair violations by dropping (or, for near-simultaneous debris, merging) the least-supported notes.
    Terminates (every pass removes a note; merging is capped and falls back to dropping). `stats`, if given, is
    filled with the number of notes removed / merged per constraint."""
    lim = {**LIMITS, **(limits or {})}
    cur = sort_notes(list(notes))
    st = stats if stats is not None else {}
    for k in ("dup", "lane_clash", "three_hands", "debris_merged", "debris", "kick_speed", "hand_speed", "hand_total", "hand_burst"):
        st.setdefault(k, 0)
    merges_left = len(cur) + 10
    while True:
        t = _times(cur, ctx)
        by = _by_tick(cur)
        drop: set[int] = set()
        move: dict[int, int] = {}  # note index -> tick it merges onto

        # 1. tick-local: dup / lane clash / three hands (drop weakest until legal)
        local = _v_tick_local(cur, by)
        if local:
            for kind, cand in local:
                cand = [i for i in cand if i not in drop]
                if kind == "three_hands":
                    while len({int(cur[i].pad) for i in cand}) > 2:
                        v = _victim(cur, cand); drop.add(v); cand.remove(v); st["three_hands"] += 1
                elif len(cand) > 1 and (kind == "dup" or len({int(cur[i].pad) for i in cand}) > 1):
                    while len(cand) > 1:
                        v = _victim(cur, cand); drop.add(v); cand.remove(v); st[kind] += 1
        else:
            # 2. debris
            deb = _v_debris(cur, t, by, lim["debris_ms"])
            if deb:
                touched: set[int] = set()
                for _, pairs in deb:
                    pairs = [(i, j) for i, j in pairs if i not in touched and j not in touched]
                    if not pairs:
                        continue
                    i, j = min(pairs, key=lambda p: min(keep_score(cur[p[0]]), keep_score(cur[p[1]])))
                    lo, hi = (i, j) if keep_score(cur[i]) <= keep_score(cur[j]) else (j, i)
                    touched.update((i, j))
                    if merges_left > 0 and _legal_merge(cur, lo, by[cur[hi].tick]):
                        move[lo] = cur[hi].tick; merges_left -= 1; st["debris_merged"] += 1
                    else:
                        drop.add(lo); st["debris"] += 1
            else:
                # 3. kick, 4. hand speed, 5. burst
                for kind, finder, sep in (("kick_speed", lambda: _v_kick(cur, t, lim["kick_ms"]), 0.0),
                                          ("hand_speed", lambda: _v_hand(cur, t, lim["hand_ms"]), 2.0),
                                          ("hand_total", lambda: _v_total(cur, t, lim["total_ms"]), 2.0),
                                          ("hand_burst", lambda: _v_burst(cur, t, lim["burst_n"], lim["burst_s"]), 2.0)):
                    viol = finder()
                    if viol:
                        used: set[int] = set()
                        for _, cand in _first_separated(viol, sep):
                            cand = [i for i in cand if i not in used]
                            if cand:
                                v = _victim(cur, cand); drop.add(v); used.update(cand); st[kind] += 1
                        break
                else:
                    break
        if not drop and not move:
            break
        nxt = []
        for i, n in enumerate(cur):
            if i in drop:
                continue
            if i in move:
                n = n.with_(tick=move[i], time=cur[by[move[i]][0]].time)
            nxt.append(n)
        cur = sort_notes(nxt)
    return cur
