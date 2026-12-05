"""Shared bits of the SageMaker (CUDA) ports of experiments/capacity/{size_train,fit_train}.py. Self-contained: needs only torch, numpy,
the shipped chartgen/{config,labels,model}.py and the shipped adtof_pytorch package (librosa / pretty_midi are stubbed: only its model class is used)."""
import sys, types, os, time, math, json
class _Stub(types.ModuleType):
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return _Stub(k)
for _n in ("librosa", "pretty_midi"):
    try:
        if os.environ.get("FORCE_STUB"): raise ImportError
        __import__(_n)
    except Exception: sys.modules[_n] = _Stub(_n)
import numpy as np, torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from chartgen.model import DrumPolicy, N_BINS
from chartgen.labels import N_CLASSES

POS_WEIGHT = 4.0


def setup_cuda(dev):
    if dev == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def atomic_save(obj, p):
    p = Path(p); tmp = p.with_name(p.name + ".tmp"); torch.save(obj, tmp); tmp.replace(p)


def spec_augment(x, rng):          # verbatim chartgen.train_sft.spec_augment
    x = x.clone(); B, T, Fq = x.shape
    for b in range(B):
        if rng.random() < 0.5:
            w = int(rng.integers(2, 10)); f0 = int(rng.integers(0, Fq - w)); x[b, :, f0:f0 + w] = 0
        x[b] *= float(rng.uniform(0.85, 1.15))
    return x


def masked_bce(logits, y, mask):   # verbatim chartgen.train_sft.masked_bce (pos_weight 4)
    pw = torch.full((N_CLASSES,), POS_WEIGHT, device=logits.device)
    l = F.binary_cross_entropy_with_logits(logits.float(), y, pos_weight=pw, reduction="none")
    return (l * mask).sum() / mask.sum().clamp(min=1)


class SizedPolicy(DrumPolicy):     # verbatim experiments/capacity/size_common.SizedPolicy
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
        return DrumPolicy(adtof_init=adtof)
    assert not adtof
    return SizedPolicy(w)


class Net(nn.Module):              # verbatim experiments/capacity/fit_common.Net
    def __init__(self, in_ch=1, filters=(32, 64), gru=(60, 60, 60), adtof_init=True):
        super().__init__()
        from adtof_pytorch.model import ADTOFFrameRNN
        base = ADTOFFrameRNN(n_bins=84, n_channels=1, conv_filters=list(filters), gru_units=list(gru),
                             context=9, output_classes=5, dropout_rate=0.3)   # its constructor runs a 1-channel dummy forward
        self.cnn_blocks, self.gru_layers = base.cnn_blocks, base.gru_layers
        if in_ch != 1:
            c0 = self.cnn_blocks[0][0]
            self.cnn_blocks[0][0] = nn.Conv2d(in_ch, c0.out_channels, c0.kernel_size, stride=c0.stride, padding=c0.padding)
        self.head = nn.Linear(gru[-1] * 2, N_CLASSES)
        nn.init.constant_(self.head.bias, -4.0)
        self.in_ch = in_ch

    def forward(self, x):
        h = x.unsqueeze(1) if x.dim() == 3 else x.permute(0, 2, 1, 3)
        for blk in self.cnn_blocks: h = blk(h)
        B, C, T, Fq = h.shape
        h = h.permute(0, 2, 3, 1).reshape(B, T, Fq * C)
        for g in self.gru_layers: h, _ = g(h)
        return self.head(h)


def n_params(m): return sum(p.numel() for p in m.parameters())


def load_pack(prefix, mix=False):
    """-> list of (x f16 [T,84] (or [T,2,84] with mix), y f32 (y2*0.5), mask f32)"""
    x = np.load(f"{prefix}_x.npy"); y2 = np.load(f"{prefix}_y2.npy"); mk = np.load(f"{prefix}_mask.npy"); offs = np.load(f"{prefix}_offs.npy")
    mx = np.load(f"{prefix}_mix.npy") if mix else None
    out = []
    for o, l in offs:
        xs = x[o:o + l] if mx is None else np.stack([x[o:o + l], mx[o:o + l]], 1)
        out.append((xs, y2[o:o + l].astype(np.float32) * 0.5, mk[o:o + l].astype(np.float32)))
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
    pw = torch.full((N_CLASSES,), 4.0); num = den = 0.0; per = []
    for x, y, mk in songs:
        z = torch.from_numpy(logits_full(m, x, dev))
        l = F.binary_cross_entropy_with_logits(z, torch.from_numpy(y), pos_weight=pw, reduction="none")
        n_, d_ = float((l * torch.from_numpy(mk)).sum()), float(mk.sum()); num += n_; den += d_; per.append(n_ / max(d_, 1))
    return num / max(den, 1), per
