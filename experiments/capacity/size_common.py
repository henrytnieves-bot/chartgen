"""Shared pieces of the model-size sweep (size_*.py): width-scaled ADTOF frame CRNN, data, monitor/loss helpers."""
import sys, os, time, math
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/heur_opt")
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from chartgen.model import DrumPolicy, N_BINS, atomic_save
from chartgen.labels import N_CLASSES
from chartgen.train_sft import masked_bce, spec_augment

OUT = Path("/Volumes/maxone/chartgen/capacity/size"); OUT.mkdir(parents=True, exist_ok=True)
RELABEL = Path("/Volumes/maxone/chartgen/instruments/relabel")
L = 400; BATCH = 16


class SizedPolicy(DrumPolicy):
    """Same architecture as DrumPolicy (ADTOF frame CRNN: 2 conv blocks + 3 BiGRU + 8-way head) with the conv channels
    (32, 64) and GRU hidden size (60 x 3) multiplied by w. Random init only."""
    def __init__(self, w: float):
        nn.Module.__init__(self)
        from adtof_pytorch.model import ADTOFFrameRNN
        base = ADTOFFrameRNN(n_bins=N_BINS, n_channels=1, conv_filters=[round(32 * w), round(64 * w)], gru_units=[round(60 * w)] * 3,
                             context=9, output_classes=5, same_padding=True, dropout_rate=0.3)
        self.cnn_blocks, self.gru_layers = base.cnn_blocks, base.gru_layers
        self.head = nn.Linear(base.output_layer.in_features, N_CLASSES)
        with torch.no_grad():
            nn.init.constant_(self.head.bias, -4.0)


def build(w: float, adtof: bool = False):
    if w == 1.0:
        return DrumPolicy(adtof_init=adtof)      # the standard size; adtof=False is plain random init of the identical net
    assert not adtof
    return SizedPolicy(w)


def n_params(m): return sum(p.numel() for p in m.parameters())


def get_corpus():
    from common import Corpus
    return Corpus()


def splits(c):
    """chart60 = threshold-tuning songs (seed 123, as the other experiments' 40-song picks); tune150 = kit tune_small (in-sample report);
    monitor = 60 further train songs, drawn (seed 7) from those in neither set, EXCLUDED from training."""
    n = len(c.train)
    chart60 = sorted(np.random.default_rng(123).choice(n, 60, replace=False).tolist())
    import kit
    md = {s.md5 for s in kit.songs("tune_small")}
    tune150 = [i for i, s in enumerate(c.train) if s["md5"] in md]
    rest = [i for i in range(n) if i not in set(chart60) | set(tune150)]
    monitor = sorted(np.random.default_rng(7).choice(rest, 60, replace=False).tolist())
    return chart60, tune150, monitor


def load_full(c, idx):
    """full songs held in RAM: list of (feats f16, y f32 (y2*0.5), mask f32)"""
    out = []
    for i in idx:
        s = c.train[i]; a, b = s["start"], s["start"] + s["len"]
        out.append((np.asarray(c.feats[a:b], np.float16), np.asarray(c.y2[a:b], np.float32) * 0.5, np.asarray(c.mask[a:b], np.float32)))
    return out


@torch.no_grad()
def logits_full(m, x16, dev, chunk=6000, overlap=200):
    m.eval(); T = len(x16); out = np.zeros((T, N_CLASSES), np.float32); s = 0
    while s < T:
        a, b = max(0, s - overlap), min(T, s + chunk + overlap)
        z = m(torch.from_numpy(x16[a:b].astype(np.float32)).unsqueeze(0).to(dev))[0].float().cpu().numpy()
        k = min(chunk, T - s); out[s:s + k] = z[s - a:s - a + k]; s += chunk
    return out


def loss_on(m, songs, dev):
    """masked BCE (pos_weight 4, as training) over whole songs, eval mode; returns (loss, per-song losses)"""
    pw = torch.full((N_CLASSES,), 4.0); num = den = 0.0; per = []
    for x, y, mk in songs:
        z = torch.from_numpy(logits_full(m, x, dev))
        l = F.binary_cross_entropy_with_logits(z, torch.from_numpy(y), pos_weight=pw, reduction="none")
        n_, d_ = float((l * torch.from_numpy(mk)).sum()), float(mk.sum()); num += n_; den += d_; per.append(n_ / max(d_, 1))
    return num / max(den, 1), per
