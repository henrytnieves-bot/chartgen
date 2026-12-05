"""E-GMD MIDI -> (times, chart pad under the target convention, fine instrument class).

Target convention: hi-hat -> y_cym(3); ride -> b_cym(5); every crash/china/splash -> g_cym(7);
high tom -> y_tom(2); mid tom -> b_tom(4); floor tom -> g_tom(6) (mid/floor are interchangeable on
b/g in charts: use `fine` to tell them apart; `TOM_AMBIGUOUS` lists the fine classes where either is fine).
Pads: 0 kick, 1 snare, 2 y_tom, 3 y_cym, 4 b_tom, 5 b_cym, 6 g_tom, 7 g_cym. pad == -1: not a chart event
(pedal hi-hat by default, tambourine/cowbell/clap which are outside the Roland map).

  uv run python experiments/instr/egmd_labels.py PATH.midi      # prints a summary
  from egmd_labels import load_midi; ev = load_midi(path)   # dict of arrays: time, pitch, vel, pad, fine (int ids), FINE names
"""
import sys
import mido
import numpy as np

PADS = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]
FINE = ["kick", "snare_head", "snare_rim", "snare_xstick", "tom_high", "tom_mid", "tom_floor",
        "hh_closed", "hh_open", "hh_pedal", "crash", "china", "splash_edge_crash", "ride_bow", "ride_bell",
        "ride_edge", "tambourine", "cowbell", "clap"]
F = {n: i for i, n in enumerate(FINE)}
# pitch -> (fine class, chart pad). Roland TD-17/TD-11 mapping, verified against the GMD documentation
# (magenta.tensorflow.org/datasets/groove, "Drum Mapping") and the E-GMD pitch histogram (pitch_counts.json).
PITCH = {
    36: ("kick", 0),
    38: ("snare_head", 1), 40: ("snare_rim", 1), 37: ("snare_xstick", 1),
    48: ("tom_high", 2), 50: ("tom_high", 2),            # Tom 1 head / rim
    45: ("tom_mid", 4), 47: ("tom_mid", 4),              # Tom 2 head / rim
    43: ("tom_floor", 6), 58: ("tom_floor", 6),          # Tom 3 head / rim (58 = vibraslap in GM, tom 3 rim on Roland)
    42: ("hh_closed", 3), 22: ("hh_closed", 3),          # bow / edge
    46: ("hh_open", 3), 26: ("hh_open", 3),
    44: ("hh_pedal", -1),                                # pedal: not charted by default (see load_midi(pedal_pad=))
    49: ("crash", 7), 57: ("crash", 7),                  # crash 1 / 2 bow
    55: ("splash_edge_crash", 7),                        # Roland crash 1 edge (GM: splash)
    52: ("china", 7),                                    # Roland crash 2 edge (GM: china)
    51: ("ride_bow", 5), 59: ("ride_edge", 5), 53: ("ride_bell", 5),
    # outside the documented Roland map; present in the data; excluded from chart pads
    54: ("tambourine", -1), 56: ("cowbell", -1), 39: ("clap", -1),
}
TOM_AMBIGUOUS = {"tom_mid", "tom_floor"}   # b_tom vs g_tom interchangeable


def load_midi(path_or_file, pedal_pad=-1, keep_unmapped=True):
    """Return dict(time[s] float64, pitch, vel, pad int8 (-1 = not a chart event), fine int8 (index into FINE), hh_pedal_cc)."""
    mid = mido.MidiFile(path_or_file) if isinstance(path_or_file, str) else mido.MidiFile(file=path_or_file)
    t = 0.0; rows = []
    for msg in mid:                       # iterating a MidiFile yields delta times in seconds (tempo-aware)
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.note in PITCH:
            rows.append((t, msg.note, msg.velocity))
        elif msg.type == "note_on" and msg.velocity > 0 and keep_unmapped:
            rows.append((t, msg.note, msg.velocity))
    a = np.array(rows, dtype=np.float64).reshape(-1, 3)
    pitch = a[:, 1].astype(int)
    fine = np.array([F[PITCH[p][0]] if p in PITCH else -1 for p in pitch], dtype=np.int8)
    pad = np.array([PITCH[p][1] if p in PITCH else -1 for p in pitch], dtype=np.int8)
    if pedal_pad >= 0:
        pad[fine == F["hh_pedal"]] = pedal_pad
    return dict(time=a[:, 0], pitch=pitch, vel=a[:, 2].astype(np.int16), pad=pad, fine=fine)


def chart_events(ev):
    """Only hits that become chart notes: (times, pads)."""
    m = ev["pad"] >= 0
    return ev["time"][m], ev["pad"][m]


if __name__ == "__main__":
    ev = load_midi(sys.argv[1])
    from collections import Counter
    print(len(ev["time"]), "hits, last at %.1fs" % ev["time"].max())
    print({FINE[k] if k >= 0 else "unmapped": v for k, v in Counter(ev["fine"].tolist()).items()})
    print({PADS[k] if k >= 0 else "none": v for k, v in Counter(ev["pad"].tolist()).items()})
