"""Pro-drums label vocabulary shared by parsing, training, rewards and chart writing.

Clone Hero 4-lane pro drums has 5 lanes (kick, red, yellow, blue, green), and the
three coloured lanes are each either a tom or a cymbal. Red is always a snare (tom).
That gives 8 output classes.
"""

from __future__ import annotations

from enum import IntEnum


class Pad(IntEnum):
    KICK = 0
    SNARE = 1
    Y_TOM = 2
    Y_CYM = 3
    B_TOM = 4
    B_CYM = 5
    G_TOM = 6
    G_CYM = 7


N_CLASSES = len(Pad)
CLASS_NAMES = [p.name.lower() for p in Pad]

# Lane index used by .chart files: 0 kick, 1 red, 2 yellow, 3 blue, 4 green.
PAD_LANE = {
    Pad.KICK: 0,
    Pad.SNARE: 1,
    Pad.Y_TOM: 2,
    Pad.Y_CYM: 2,
    Pad.B_TOM: 3,
    Pad.B_CYM: 3,
    Pad.G_TOM: 4,
    Pad.G_CYM: 4,
}
CYMBALS = {Pad.Y_CYM, Pad.B_CYM, Pad.G_CYM}
HAND_PADS = [p for p in Pad if p != Pad.KICK]

# .chart cymbal flag note numbers per lane.
CHART_CYM_FLAG = {2: 66, 3: 67, 4: 68}

# ADTOF 5-class output order: BD, SD, TT, HH, CY(+RD). Used to initialise the
# 8-class head from the pretrained 5-class head.
ADTOF_TO_PADS = {
    0: [Pad.KICK],
    1: [Pad.SNARE],
    2: [Pad.Y_TOM, Pad.B_TOM, Pad.G_TOM],
    3: [Pad.Y_CYM],
    4: [Pad.B_CYM, Pad.G_CYM],
}


def pad_from_lane(lane: int, cymbal: bool) -> Pad:
    if lane == 0:
        return Pad.KICK
    if lane == 1:
        return Pad.SNARE
    if lane == 2:
        return Pad.Y_CYM if cymbal else Pad.Y_TOM
    if lane == 3:
        return Pad.B_CYM if cymbal else Pad.B_TOM
    if lane == 4:
        return Pad.G_CYM if cymbal else Pad.G_TOM
    raise ValueError(f"bad lane {lane}")
