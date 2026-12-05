"""Step 2 data: spectral-onset candidates on human-charted songs where checkpoint B charts no cymbal within 40 ms, with spectral evidence
(chartgen.rescue_feats) and the human chart's cymbals near them.  usage: CHARTGEN_CACHE=.../cache_big uv run python experiments/post/rescue_data.py <split>
-> /Volumes/maxone/chartgen/post/rescue/cand_<split>.npz  (cols: song, t, frame, X[12], R[12], flags, pB/pG/pY)"""
import sys, pickle
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/post"); sys.path.insert(0, "src")
import numpy as np
from common import Corpus
import streams_lib as L
from chartgen.tempo import Grid, GRIDS, MAX_ERR, RES
from chartgen.labels import PAD_LANE, Pad
from chartgen.events import decode
from chartgen import rescue_feats as RF

OUT = "/Volumes/maxone/chartgen/post/rescue/"
ISO = 0.4      # a blue/green cymbal is "isolated" (crash-like, not a ride run) when no other blue/green within 0.4 s before it
def near(sorted_t, t, w):
    if len(sorted_t) == 0: return np.zeros(len(t), bool)
    i = np.clip(np.searchsorted(sorted_t, t), 1, len(sorted_t) - 1) if len(sorted_t) > 1 else np.zeros(len(t), int)
    d = np.minimum(np.abs(sorted_t[np.clip(i, 0, len(sorted_t) - 1)] - t), np.abs(sorted_t[np.clip(i - 1, 0, len(sorted_t) - 1)] - t))
    return d <= w

def q1(times, grid):
    """quantize() of a single note, vectorised: coarsest grid within MAX_ERR, else the smallest error."""
    b = grid.sec_to_beat(np.asarray(times, float)); k = np.floor(b); frac = b - k
    best_tk = np.zeros(len(b), np.int64); best_err = np.full(len(b), np.inf); done = np.zeros(len(b), bool)
    for g in GRIDS:
        q = np.round(frac * g) / g; err = np.abs(q - frac); tk = np.round((k + q) * RES).astype(np.int64)
        ok = (err <= MAX_ERR) & ~done; best_tk[ok] = tk[ok]; best_err[ok] = err[ok]; done |= ok
        bet = ~done & (err < best_err); best_tk[bet] = tk[bet]; best_err[bet] = err[bet]
    return best_tk

DUP, SPACING = 0.10, 0.5
CYMS = (3, 5, 7); HANDS = {1, 2, 3, 4, 5, 6, 7}
def blocked_flags(notes, times, grid):
    """Would post_rescue refuse to put a green cymbal at these times (cymbal / green lane / two hand notes already on the tick)?"""
    nt = np.array([n.time for n in notes]); nk = np.array([n.tick for n in notes]); o = np.argsort(nt, kind="stable"); nt, nk = nt[o], nk[o]
    by = {}
    for n in notes: by.setdefault(n.tick, set()).add(int(n.pad))
    tk = q1(times, grid)
    j = np.searchsorted(nt, times)
    out = np.zeros(len(times), bool)
    ct = np.sort([n.time for n in notes if int(n.pad) in CYMS]); gt = np.sort([n.time for n in notes if int(n.pad) == 7])
    # duplicate-hit guard: a candidate within DUP of a charted cymbal is the same hit seen 40-100 ms apart (decode time vs flux peak), within SPACING of a charted crash it is its decay
    dup = near(ct, times, DUP) | near(gt, times, SPACING)
    for i, t in enumerate(times):
        jj = int(j[i]); nr = [x for x in (jj - 1, jj) if 0 <= x < len(nt) and abs(nt[x] - t) <= 0.03]
        tick = int(nk[min(nr, key=lambda x: abs(nt[x] - t))]) if nr else int(tk[i])
        here = by.get(tick, set())
        out[i] = dup[i] or any(q in CYMS for q in here) or any(PAD_LANE[Pad(q)] == PAD_LANE[Pad.G_CYM] for q in here) or len(here & HANDS) >= 2
    return out

def build(split):
    c = Corpus(); d = {s["md5"]: s for s in c.songs}
    bs = pickle.load(open("/Volumes/maxone/chartgen/post/crash/bundle_%s.pkl" % split, "rb"))
    rows = []; songs = []; lag = []; pos_total = cover = 0
    for si, b in enumerate(bs):
        s = d[b["md5"]]; F = c.song_feats(s); probs = b["probs"].astype(np.float32); th = b["th"]
        ev = decode(probs, th); pads = np.asarray(ev.pads); tm = np.asarray(ev.times)
        bcym = np.sort(tm[np.isin(pads, [3, 5, 7])])
        ht = np.asarray(b["htimes"], float); hp = np.asarray(b["hpads"])
        bg = np.sort(ht[np.isin(hp, [5, 7])]); allc = np.sort(ht[np.isin(hp, [3, 5, 7])]); yel = np.sort(ht[hp == 3])
        kick = np.sort(ht[hp == 0]); snare = np.sort(ht[hp == 1])
        hi = RF.high_band(F); base = RF.floor_of(hi); fl = RF.hi_flux(F)
        on = RF.onsets(F, flux=fl); X = RF.feats_at(F, on, hi, base); R = RF.rank_within(X)
        t = on / 100.0
        # human blue/green isolated: no other blue/green within ISO before it
        prev = np.r_[-9.0, bg[:-1]] if len(bg) else np.zeros(0)
        iso_bg = bg[(bg - prev) > ISO] if len(bg) else bg
        # coverage of isolated, B-uncharted human blue/green by a spectral onset (any, regardless of candidate filter)
        unch = iso_bg[~near(bcym, iso_bg, 0.04)] if len(iso_bg) else iso_bg
        pos_total += len(unch); cover += int(near(np.sort(t), unch, 0.05).sum()) if len(unch) else 0
        free = ~near(bcym, t, 0.04)
        flags = np.stack([near(bg, t, 0.05), near(iso_bg, t, 0.05), near(allc, t, 0.05), near(yel, t, 0.05), near(kick, t, 0.03), near(snare, t, 0.03)], 1)
        notes = L.model_notes(probs, th, Grid(b["knots"], [], []))
        blk = blocked_flags(notes, t, Grid(b["knots"], [], []))
        pm = np.stack([probs[np.clip(on + k, 0, len(probs) - 1)][:, [3, 5, 7]] for k in range(-2, 3)]).max(0)
        k = np.flatnonzero(free)
        # lag between human blue/green and nearest onset
        if len(bg):
            j = np.clip(np.searchsorted(t, bg), 1, len(t) - 1); dd = np.where(np.abs(t[j] - bg) < np.abs(t[j - 1] - bg), t[j] - bg, t[j - 1] - bg); lag += dd[np.abs(dd) < 0.1].tolist()
        for i in k:
            rows.append((si, t[i], on[i], *X[i], *R[i], *flags[i], *pm[i], float(blk[i])))
        songs.append((b["md5"], len(F) / 100.0, len(on), len(k)))
    A = np.array(rows, np.float32)
    np.savez(OUT + f"cand_{split}.npz", A=A, songs=np.array([s[0] for s in songs]), dur=np.array([s[1] for s in songs]), n_on=np.array([s[2] for s in songs]), n_free=np.array([s[3] for s in songs]))
    print(split, "songs", len(bs), "candidates", len(A), "onsets/song", np.mean([s[2] for s in songs]).round(0), "free/song", np.mean([s[3] for s in songs]).round(0),
          "| isolated human blue/green not charted by B:", pos_total, "of which have a spectral onset within 50 ms:", cover,
          "| onset lag vs human blue/green (ms) median", round(1000 * float(np.median(lag)), 1), "iqr", np.round(1000 * np.percentile(lag, [25, 75]), 1))

if __name__ == "__main__":
    build(sys.argv[1])
