"""Real-recording test bench: score any predictor against the TRUE instrument of every hit (MDB Drums).

    tracks(cond) -> [Track]           cond = "sep" (Demucs stem from the full mix: what inference sees) or "clean"
    Track: name, feats [T,84], act [T,5] (ADTOF), env [T], audio4k [T*40], n_frames, seconds, stem_path (sep stem, flac)
           .times / .labels = MDB subclass annotation (analysis only)
    score({name: Events}, cond)       Events.pads use the chart classes 0..7 (kick, snare, y_tom, y_cym, b_tom, b_cym, g_tom, g_cym)

Target convention (the user's): hi-hat -> y_cym, ride -> b_cym, crash (incl. china, splash) -> g_cym,
high toms -> y_tom, lower toms -> b_tom or g_tom (interchangeable: scored as one class).
Optional notes (ghost snares, pedal hi-hat, tambourine) are neither required nor penalised.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from chartgen import config  # noqa: E402
from chartgen.events import Events  # noqa: E402

PROC = config.DATA_ROOT / "instruments" / "mdb_proc"
TOL = 0.05
CLASSES = ["kick", "snare", "hihat", "ride", "crash", "high_tom", "low_tom"]
# MDB subclass -> scoring class
REQ = {"KD": "kick", "SD": "snare", "SDB": "snare", "SDF": "snare", "SDD": "snare", "SDNS": "snare", "SST": "snare",
       "CHH": "hihat", "OHH": "hihat", "RDC": "ride", "RDB": "ride", "CRC": "crash", "CHC": "crash", "SPC": "crash",
       "HIT": "high_tom", "MHT": "high_tom", "HFT": "low_tom", "LFT": "low_tom"}
OPT = {"SDG": "snare", "PHH": "hihat", "TMB": "hihat"}
# chart pad -> scoring class
PAD = {0: "kick", 1: "snare", 2: "high_tom", 3: "hihat", 4: "low_tom", 5: "ride", 6: "low_tom", 7: "crash"}


def tracks(cond: str = "sep") -> list:
    out = []
    for p in sorted(PROC.glob("*.npz")):
        z = np.load(p)
        f = z[f"feats_{cond}"].astype(np.float32)
        out.append(SimpleNamespace(
            name=p.stem, cond=cond, feats=f, act=z[f"act_{cond}"].astype(np.float32), env=z[f"env_{cond}"].astype(np.float32),
            audio4k=z[f"audio4k_{cond}"].astype(np.float32), n_frames=f.shape[0], seconds=f.shape[0] / 100,
            key=p.stem, stem_path=PROC / "stems" / f"{p.stem}.flac", times=z["times"], labels=z["labels"]))
    return out


def _match(e: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Greedy one-to-one matching (same as chartgen.events.match_count); returns bool mask over e."""
    m = np.zeros(len(e), bool)
    i = j = 0
    while i < len(e) and j < len(r):
        d = e[i] - r[j]
        if abs(d) <= TOL:
            m[i] = True; i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return m


def _pairs(e: np.ndarray, r: np.ndarray) -> list:
    """Greedy one-to-one matching of two sorted time arrays; returns [(index in e, index in r)]."""
    out = []
    i = j = 0
    while i < len(e) and j < len(r):
        d = e[i] - r[j]
        if abs(d) <= TOL:
            out.append((i, j)); i += 1; j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return out


def _cym_1to1(et, ec, rt, rc, ot=None, ocl=None) -> np.ndarray:
    """One-to-one cymbal confusion [3,4]: each predicted cymbal event is used for at most one reference hit.
    Same-class pairs are taken first (as the F1 does), then predicted events that fit an optional label of their own
    class are set aside, then leftover reference hits are paired with leftover predicted cymbal events of another class."""
    names = ("hihat", "ride", "crash")
    M = np.zeros((3, 4), np.int64)
    eo, ro = np.argsort(et, kind="stable"), np.argsort(rt, kind="stable")
    et, ec, rt, rc = et[eo], ec[eo], rt[ro], rc[ro]
    eu, ru = np.zeros(len(et), bool), np.zeros(len(rt), bool)
    for k, c in enumerate(names):
        ei, ri = np.flatnonzero(ec == c), np.flatnonzero(rc == c)
        for a, b in _pairs(et[ei], rt[ri]):
            eu[ei[a]] = ru[ri[b]] = True; M[k, k] += 1
        if ot is not None and len(ot):
            ei = np.flatnonzero((ec == c) & ~eu)
            for a, _ in _pairs(et[ei], np.sort(ot[ocl == c])):
                eu[ei[a]] = True
    ei, ri = np.flatnonzero(~eu), np.flatnonzero(~ru)
    for a, b in _pairs(et[ei], rt[ri]):
        ru[ri[b]] = True; M[names.index(rc[ri[b]]), names.index(ec[ei[a]])] += 1
    for b in np.flatnonzero(~ru):
        M[names.index(rc[b]), 3] += 1
    return M


def score(preds: dict, cond: str = "sep", trs: list | None = None, req: dict = REQ, opt: dict = OPT) -> dict:
    """preds: {track name: Events}. trs / req / opt let another dataset (same Track fields, its own label
    maps onto CLASSES) reuse this scorer; by default the MDB tracks of `cond` and the MDB label maps."""
    REQ_, OPT_ = req, opt
    cnt = {c: np.zeros(3, np.int64) for c in CLASSES}  # tp, n_est, n_ref
    cym = np.zeros((3, 4), np.int64)  # rows: ref hihat / ride / crash; cols: predicted hihat / ride / crash / nothing
    cym1 = np.zeros((3, 4), np.int64)  # same, one-to-one (a predicted event is never credited to two reference hits)
    for tr in (trs if trs is not None else tracks(cond)):
        ev = preds[tr.name]
        ec = np.array([PAD[int(p)] for p in ev.pads], dtype=object)
        et = np.asarray(ev.times, float)
        lab = np.array([str(x) for x in tr.labels], dtype=object)
        for c in CLASSES:
            e = np.sort(et[ec == c])
            r = np.sort(tr.times[np.array([REQ_.get(x) == c for x in lab], bool)])
            o = np.sort(tr.times[np.array([OPT_.get(x) == c for x in lab], bool)])
            m = _match(e, r)
            extra = e[~m]
            forgiven = _match(extra, o).sum() if len(o) else 0
            cnt[c] += (m.sum(), len(e) - forgiven, len(r))
        ci = np.isin(ec, ["hihat", "ride", "crash"])
        ct, cc = et[ci], ec[ci]
        rcl = np.array([REQ_.get(x) for x in lab], dtype=object)
        ocl = np.array([OPT_.get(x) for x in lab], dtype=object)
        rm, om = np.isin(rcl, ["hihat", "ride", "crash"]), np.isin(ocl, ["hihat", "ride", "crash"])
        cym1 += _cym_1to1(ct, cc, np.asarray(tr.times, float)[rm], rcl[rm], np.asarray(tr.times, float)[om], ocl[om])
        for k, c in enumerate(("hihat", "ride", "crash")):
            for t in tr.times[np.array([REQ_.get(x) == c for x in lab], bool)]:
                if len(ct):
                    j = int(np.argmin(np.abs(ct - t)))
                    if abs(ct[j] - t) <= TOL:
                        cym[k, ("hihat", "ride", "crash").index(cc[j])] += 1
                        continue
                cym[k, 3] += 1

    def prf(tp, ne, nr):
        p = tp / ne if ne else 0.0
        r = tp / nr if nr else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    per = {c: dict(zip(("p", "r", "f1"), (round(x, 3) for x in prf(*cnt[c]))), n_ref=int(cnt[c][2]), n_est=int(cnt[c][1])) for c in CLASSES}
    tot = sum(cnt.values())
    rc = cym[1:3, 1:3]
    return {"f1": round(prf(*tot)[2], 4), "per_class": per,
            "cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none": cym.tolist(),
            "cym_1to1": cym1.tolist(),
            "ride_crash_colour_acc": round(float(np.trace(rc) / max(1, rc.sum())), 3),
            "ride_crash_detected_as_either": int(rc.sum()), "ride_crash_ref": int(cym[1:3].sum())}


def summary(name: str, r: dict) -> str:
    pc = r["per_class"]
    return (f"{name:28s} F1 {r['f1']:.3f} | " + " ".join(f"{c} {pc[c]['f1']:.2f}" for c in CLASSES)
            + f" | ride/crash colour acc {r['ride_crash_colour_acc']:.2f} on {r['ride_crash_detected_as_either']}/{r['ride_crash_ref']}")
