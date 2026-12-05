"""Shared pieces of the instrument-supervised fine-tuning pilot (ipilot_*)."""
import sys
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F

OUT = Path("/Volumes/maxone/chartgen/instruments/ipilot")
RELABEL = Path("/Volumes/maxone/chartgen/instruments/relabel")
POS_WEIGHT = 4.0
PADS = ["kick", "snare", "y_tom", "y_cym", "b_tom", "b_cym", "g_tom", "g_cym"]


def pair_loss(zb, zg, yb, yg, mb, mg):
    """BCE (pos_weight 4) on p_any = 1-(1-p_b)(1-p_g) against max(y_b, y_g); returns (loss_elems, mask)."""
    lq = (F.logsigmoid(-zb) + F.logsigmoid(-zg)).clamp(max=-1e-6)   # log(1 - p_any)
    lp = torch.log(-torch.expm1(lq)).clamp(min=-30.0)               # log p_any
    y = torch.maximum(yb, yg)
    return -(POS_WEIGHT * y * lp + (1 - y) * lq), torch.minimum(mb, mg)


def loss_fn(logits, y, mask, merge_cym=False, merge_tom=False):
    """Masked BCE over 8 columns; optional merged-colour terms replace (b_cym,g_cym) and/or (b_tom,g_tom)."""
    pw = torch.full((8,), POS_WEIGHT, device=logits.device)
    l = F.binary_cross_entropy_with_logits(logits, y, pos_weight=pw, reduction="none")
    m = mask.clone()
    for flag, b, g in ((merge_tom, 4, 6), (merge_cym, 5, 7)):
        if flag:
            lp, mp = pair_loss(logits[..., b], logits[..., g], y[..., b], y[..., g], mask[..., b], mask[..., g])
            l = l.clone(); l[..., b] = lp
            m[..., b] = mp; m[..., g] = 0
    return (l * m).sum() / m.sum().clamp(min=1)


def p_any(P, b, g):
    return 1 - (1 - P[..., b]) * (1 - P[..., g])
