"""Context-augmented drum policy, warm-started from sft.pt.

ContextPolicy = DrumPolicy backbone (CNN + 3 BiGRU, from sft.pt) -> optional context modules -> sft head.
Every context module is residual with a zero-initialised output projection, so at step 0 the model
is exactly sft.pt and any change is learned.

Context modules
- attn:  Transformer encoder on a 4x time-downsampled copy of the GRU output (25 fps tokens),
         upsampled back and added residually. Long-range (whole-crop / 60 s chunk) lane context.
- gru:   one extra BiGRU layer (residual).
- film:  song-level conditioning: attention-pooled embedding of the backbone output over the whole
         sequence -> FiLM (gamma, beta) on the GRU output. At inference the pool spans the WHOLE song
         (two-pass predict), during training it spans the crop.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from chartgen.labels import N_CLASSES
from chartgen.model import DrumPolicy

H = 120


class AttnCtx(nn.Module):
    def __init__(self, d=128, layers=2, heads=4, down=4, dropout=0.1):
        super().__init__()
        self.down = down
        self.inp = nn.Linear(H, d)
        self.pos = nn.Conv1d(d, d, 7, padding=3, groups=d)  # conv positional encoding (length-agnostic)
        el = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(el, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, H)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, h, valid=None):
        B, T, _ = h.shape
        z = self.inp(h).transpose(1, 2)  # B d T
        pad = (-T) % self.down
        if pad:
            z = F.pad(z, (0, pad))
        z = F.avg_pool1d(z, self.down)  # B d T'
        z = z + self.pos(z)
        z = z.transpose(1, 2)
        kpm = None
        if valid is not None:
            v = F.pad(valid.float(), (0, pad))
            v = F.max_pool1d(v.unsqueeze(1), self.down).squeeze(1)
            kpm = v < 0.5
        z = self.enc(z, src_key_padding_mask=kpm)
        z = self.out(z)  # B T' H
        z = z.repeat_interleave(self.down, dim=1)[:, :T]
        return h + z


class GruCtx(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(H, H // 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(H, H)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, h, valid=None):
        return h + self.out(self.gru(h)[0])


class SongFilm(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.key = nn.Linear(H, 1)
        self.val = nn.Sequential(nn.Linear(H, d), nn.GELU(), nn.Linear(d, d))
        self.film = nn.Linear(d, 2 * H)
        nn.init.zeros_(self.film.weight); nn.init.zeros_(self.film.bias)

    def pool_stats(self, h, valid=None):
        """(sum_w * v, sum_w) so chunks can be combined exactly for whole-song pooling."""
        w = torch.exp(self.key(h).clamp(-20, 20))  # B T 1
        if valid is not None:
            w = w * valid.unsqueeze(-1).float()
        return (w * self.val(h)).sum(1), w.sum(1)

    def apply(self, h, emb):
        g, b = self.film(emb).chunk(2, -1)
        return h * (1 + g.unsqueeze(1)) + b.unsqueeze(1)

    def forward(self, h, valid=None, emb=None):
        if emb is None:
            s, w = self.pool_stats(h, valid)
            emb = s / w.clamp(min=1e-6)
        return self.apply(h, emb)


class ContextPolicy(nn.Module):
    def __init__(self, base: DrumPolicy, attn=False, gru=False, film=False, attn_layers=2):
        super().__init__()
        self.cnn_blocks, self.gru_layers, self.head = base.cnn_blocks, base.gru_layers, base.head
        self.film = SongFilm() if film else None
        self.extra = nn.ModuleList()
        if gru:
            self.extra.append(GruCtx())
        if attn:
            self.extra.append(AttnCtx(layers=attn_layers))

    def new_params(self):
        ps = list(self.extra.parameters())
        if self.film is not None:
            ps += list(self.film.parameters())
        return ps

    def backbone(self, x):
        h = x.unsqueeze(1)
        for blk in self.cnn_blocks:
            h = blk(h)
        B, C, T, Fq = h.shape
        h = h.permute(0, 2, 3, 1).reshape(B, T, Fq * C)
        for g in self.gru_layers:
            h, _ = g(h)
        return h

    def ctx(self, h, valid=None, emb=None):
        if self.film is not None:
            h = self.film(h, valid, emb)
        for m in self.extra:
            h = m(h, valid)
        return h

    def forward(self, x, valid=None):
        return self.head(self.ctx(self.backbone(x), valid))


@torch.no_grad()
def predict_song(model: ContextPolicy, feats: np.ndarray, device: str, chunk: int = 6000, overlap: int = 200,
                 ctx_chunk: int = 6000, ctx_overlap: int = 400) -> np.ndarray:
    """Two-pass: backbone over overlapping chunks -> full-song h; whole-song FiLM embedding;
    context modules over (possibly smaller) overlapping chunks."""
    model.eval()
    T = feats.shape[0]
    hs = torch.zeros(T, H)
    s = 0
    while s < T:
        a, b = max(0, s - overlap), min(T, s + chunk + overlap)
        h = model.backbone(torch.from_numpy(feats[a:b]).unsqueeze(0).to(device))[0].float().cpu()
        hs[s: min(T, s + chunk)] = h[s - a: s - a + min(chunk, T - s)]
        s += chunk
    hd = hs.to(device).unsqueeze(0)
    emb = None
    if model.film is not None:
        sm, w = model.film.pool_stats(hd)
        emb = sm / w.clamp(min=1e-6)
    out = np.zeros((T, N_CLASSES), np.float32)
    s = 0
    while s < T:
        a, b = max(0, s - ctx_overlap), min(T, s + ctx_chunk + ctx_overlap)
        p = torch.sigmoid(model.head(model.ctx(hd[:, a:b], None, emb)))[0].float().cpu().numpy()
        out[s: min(T, s + ctx_chunk)] = p[s - a: s - a + min(ctx_chunk, T - s)]
        s += ctx_chunk
    return out
