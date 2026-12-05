"""Second real-recording test bench: ENST-Drums minus-one tracks (3 drummers, real kits, true per-instrument labels).

    tracks(cond, subset=None) -> [Track]   cond = "sep" (Demucs stem of drums+accompaniment mix: what inference sees) or "clean"
                                           (the dataset's wet drum mix alone). subset = None (all 64) | "real" (28 tracks with a real
                                           minus-one CD backing) | "midi" (36 tracks with MIDI-synth backing)
    Track fields as mdb.tracks (feats, act, env, audio4k, n_frames, seconds, stem_path, times, labels = native ENST label)
    score({name: Events}, cond, subset=None, toms="collapse")   -> same dict as mdb.score

Label mapping (native ENST labels; see Gillet & Richard 2006 Table 2 and the sequence file names; counts in label_counts()):
  kick  bd | snare  sd, sd- (snare wires off, per file name "snare-drum-no-snare"), rs rim shot, cs cross stick
  hihat chh, ohh (pedal hi-hat strokes are only in the "hits" files, not in minus-one tracks)
  ride  rc2 (drummer 1), rc3, rc4 (drummers 2, 3: "rc<k>" = ride, k-th cymbal from the left)
  crash c1 (drummer 1: the file "crash-cymbal" is labelled c1), cr1, cr2, cr5, ch1 / ch5 (chinese), spl2 (splash)
  toms  mt mid, lmt low-mid, lt low, lft lowest, mtr / ltr (rim hits): NO tom is labelled "high". toms="collapse" (default) scores them
        as one class (low_tom) and maps predicted y_tom pads onto it, so high_tom has n_ref 0. toms="split" instead calls mt a
        high_tom (a guess: the highest labelled tom) and the rest low_tom.
  optional (neither required nor penalised): c4 (drummer 3: file names say "ride-cymbal-2" and "ride-cymbal-played-as-crash", so
        ride or crash is accepted); cb cowbell, sweep, sticks are ignored and NOT forgiven.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mdb  # noqa: E402
from chartgen import config  # noqa: E402

PROC = config.DATA_ROOT / "instruments" / "enst" / "proc"
CLASSES = mdb.CLASSES
REQ = {"bd": "kick", "sd": "snare", "sd-": "snare", "rs": "snare", "cs": "snare",
       "chh": "hihat", "ohh": "hihat",
       "rc2": "ride", "rc3": "ride", "rc4": "ride",
       "c1": "crash", "cr1": "crash", "cr2": "crash", "cr5": "crash", "ch1": "crash", "ch5": "crash", "spl2": "crash",
       "mt": "low_tom", "lmt": "low_tom", "lt": "low_tom", "lft": "low_tom", "mtr": "low_tom", "ltr": "low_tom"}
REQ_SPLIT = {**REQ, "mt": "high_tom", "mtr": "high_tom"}
OPT = {"c4": "crash", "c4#ride": "ride"}  # c4 rows are duplicated as c4#ride in tracks()


def tracks(cond: str = "sep", subset: str | None = None) -> list:
    out = []
    for p in sorted(PROC.glob("*.npz")):
        if subset == "real" and "_MIDI-" in p.stem or subset == "midi" and "_MIDI-" not in p.stem:
            continue
        z = np.load(p)
        f = z[f"feats_{cond}"].astype(np.float32)
        t, lab = z["times"], np.array([str(x) for x in z["labels"]], dtype=object)
        c4 = lab == "c4"
        t, lab = np.concatenate([t, t[c4]]), np.concatenate([lab, np.array(["c4#ride"] * int(c4.sum()), dtype=object)])
        out.append(SimpleNamespace(
            name=p.stem, cond=cond, feats=f, act=z[f"act_{cond}"].astype(np.float32), env=z[f"env_{cond}"].astype(np.float32),
            audio4k=z[f"audio4k_{cond}"].astype(np.float32), n_frames=f.shape[0], seconds=f.shape[0] / 100,
            key=p.stem, stem_path=PROC / "stems" / f"{p.stem}.flac", times=t, labels=lab, drummer=int(p.stem[1])))
    return out


def label_counts(trs: list | None = None) -> dict:
    trs = trs if trs is not None else tracks("sep")
    c = {}
    for t in trs:
        for l in t.labels:
            if l != "c4#ride":
                c[l] = c.get(l, 0) + 1
    return dict(sorted(c.items(), key=lambda kv: -kv[1]))


def score(preds: dict, cond: str = "sep", subset: str | None = None, toms: str = "collapse", trs: list | None = None,
          c1: str = "crash") -> dict:
    """c1="crash" (default, as before): drummer 1's only crash cymbal "c1" is a required crash.
    c1="optional": c1 is treated like c4 (ride or crash both accepted, neither required). Drummer 1 plays c1 as a
    time-keeping pattern (every 0.19-0.25 s) for most of its 459 hits, which no lane convention settles."""
    trs = trs if trs is not None else tracks(cond, subset)
    req0 = dict(REQ if toms == "collapse" else REQ_SPLIT); opt0 = dict(OPT)
    if c1 == "optional":
        req0.pop("c1"); opt0.update({"c1": "crash", "c1#ride": "ride"})
        new = []
        for t in trs:
            m = t.labels == "c1"
            d = dict(vars(t)); d["times"] = np.concatenate([t.times, t.times[m]])
            d["labels"] = np.concatenate([t.labels, np.array(["c1#ride"] * int(m.sum()), dtype=object)])
            new.append(SimpleNamespace(**d))
        trs = new
    if toms == "collapse":  # predicted high-tom pad -> the single tom class (pad 4 = low_tom)
        preds = {k: SimpleNamespace(times=e.times, pads=np.where(np.asarray(e.pads) == 2, 4, np.asarray(e.pads)), probs=e.probs)
                 for k, e in preds.items()}
    return mdb.score(preds, cond, trs=trs, req=req0, opt=opt0)


summary = mdb.summary
