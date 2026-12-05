"""Label maps for the instrument-labelled cache: STAR / E-GMD annotations -> (times, chart pad, fine class, mask events).

Pads: 0 kick 1 snare 2 y_tom 3 y_cym 4 b_tom 5 b_cym 6 g_tom 7 g_cym.
Each loader returns dict(time, pad (int8, -1 = not a chart event), fine (list of str), ign (list of (time, [pads to mask])))
`ign` = regions (+-3 frames) where the listed pad classes get mask 0 (pedal hh, tambourine, clap ...).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import egmd_labels as EL

STAR_MAP = {"BD": 0, "SD": 1, "SS": 1, "CHH": 3, "OHH": 3, "HT": 2, "MT": 4, "LT": 6,
            "RD": 5, "RB": 5, "CRC": 7, "SPC": 7, "CHC": 7}
STAR_IGN = {"PHH": [3], "TB": [3, 1], "CLP": [3, 1], "CL": [], "CB": []}   # classes ignored; masks for hh+snare around TB/CLP
STAR_CLASSES = ["BD", "SD", "SS", "CHH", "PHH", "OHH", "HT", "MT", "LT", "RD", "RB", "CRC", "SPC", "CHC", "CL", "CLP", "TB", "CB"]
EG_IGN = {"hh_pedal": [3]}        # pedal hi-hat: mask y_cym; tambourine/cowbell/clap: also masked (hh+snare) so not taught as silence
EG_IGN_EXTRA = {"tambourine": [3, 1], "cowbell": [], "clap": [3, 1]}


def load_star(path):
    t, f = [], []
    for line in open(path):
        p = line.split()
        if len(p) >= 2:
            t.append(float(p[0])); f.append(p[1])
    t = np.array(t); o = np.argsort(t, kind="stable"); t = t[o]; f = [f[i] for i in o]
    pad = np.array([STAR_MAP.get(c, -1) for c in f], np.int8)
    ign = [(ti, STAR_IGN[c]) for ti, c in zip(t, f) if c in STAR_IGN and STAR_IGN[c]]
    unk = sorted({c for c in f if c not in STAR_MAP and c not in STAR_IGN})
    assert not unk, unk
    return dict(time=t, pad=pad, fine=f, ign=ign)


def load_egmd(path):
    ev = EL.load_midi(path)
    fine = [EL.FINE[k] if k >= 0 else "unmapped_%d" % p for k, p in zip(ev["fine"], ev["pitch"])]
    ign = []
    for ti, fn in zip(ev["time"], fine):
        m = EG_IGN.get(fn) or EG_IGN_EXTRA.get(fn)
        if m:
            ign.append((ti, m))
    pad = ev["pad"].astype(np.int8)
    return dict(time=ev["time"], pad=pad, fine=fine, ign=ign, pitch=ev["pitch"])
