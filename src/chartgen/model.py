"""Policy network: ADTOF Frame-RNN backbone with an 8-class pro-drums head.

The backbone (CNN + 3 BiGRU) is initialised from ADTOF's pretrained weights, which
were trained on rhythm-game charts with 5 merged classes (BD, SD, TT, HH, CY). The
new 8-way head (kick, snare, Y/B/G tom, Y/B/G cymbal) is initialised by copying the
matching ADTOF output rows, so training starts from a working transcriber that only
has to learn the lane/tom-vs-cymbal split and charting conventions.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from . import config
from .labels import ADTOF_TO_PADS, N_CLASSES

N_BINS = 84


class DrumPolicy(nn.Module):
    def __init__(self, adtof_init: bool = True):
        super().__init__()
        from adtof_pytorch import create_frame_rnn_model, get_default_weights_path, load_pytorch_weights

        base = create_frame_rnn_model(N_BINS)
        if adtof_init:
            w = get_default_weights_path()
            if w and Path(w).exists():
                base = load_pytorch_weights(base, w, strict=False)
        self.cnn_blocks = base.cnn_blocks
        self.gru_layers = base.gru_layers
        hidden = base.output_layer.in_features
        self.head = nn.Linear(hidden, N_CLASSES)
        with torch.no_grad():
            if adtof_init:
                W, b = base.output_layer.weight, base.output_layer.bias
                for src, dsts in ADTOF_TO_PADS.items():
                    for d in dsts:
                        self.head.weight[d] = W[src]
                        # split mass between the lanes that share one ADTOF class
                        self.head.bias[d] = b[src] - torch.log(torch.tensor(float(len(dsts))))
            else:
                nn.init.constant_(self.head.bias, -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, T, 84] features -> logits [B, T, 8]."""
        h = x.unsqueeze(1)  # [B, 1, T, F]
        for blk in self.cnn_blocks:
            h = blk(h)
        B, C, T, F = h.shape
        h = h.permute(0, 2, 3, 1).reshape(B, T, F * C)
        for gru in self.gru_layers:
            h, _ = gru(h)
        return self.head(h)

    @torch.no_grad()
    def predict(self, feats: torch.Tensor, chunk: int = 6000, overlap: int = 200) -> torch.Tensor:
        """Full-song probabilities [T, 8], chunked to bound memory."""
        self.eval()
        T = feats.shape[0]
        out = torch.zeros(T, N_CLASSES)
        dev = next(self.parameters()).device
        s = 0
        while s < T:
            a, b = max(0, s - overlap), min(T, s + chunk + overlap)
            p = torch.sigmoid(self(feats[a:b].unsqueeze(0).to(dev)))[0].cpu()
            out[s: min(T, s + chunk)] = p[s - a: s - a + min(chunk, T - s)]
            s += chunk
        return out


def save(model: DrumPolicy, name: str, extra: dict | None = None) -> Path:
    config.ensure_dirs()
    p = Path(name) if "/" in name else config.CHECKPOINT_DIR / name
    atomic_save({"state_dict": model.state_dict(), **(extra or {})}, p)
    return p


def atomic_save(obj, p: Path) -> None:
    """Write then rename, so an interrupted write (e.g. the data drive dropping out)
    never leaves a truncated checkpoint behind."""
    tmp = p.with_name(p.name + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(p)


def load(name: str, device: str = "cpu") -> tuple[DrumPolicy, dict]:
    p = Path(name) if "/" in name else config.CHECKPOINT_DIR / name
    ck = torch.load(p, map_location="cpu", weights_only=False)
    m = DrumPolicy(adtof_init=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device), ck
