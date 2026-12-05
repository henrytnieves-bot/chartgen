"""Shared code for the 'can it fit 20 songs' capacity test. Not part of the chartgen package."""
import json, math, os, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np, torch
from torch import nn
from common import Corpus, decode_fast, score, tune_thresholds, predict
from chartgen.model import DrumPolicy, load
from chartgen.labels import CLASS_NAMES, N_CLASSES
from chartgen.events import prf

OUT = "/Volumes/maxone/chartgen/capacity/fit"
SEL = f"{OUT}/selection.json"
MAXLEN = 48000          # 8 minutes at 100 fps
L = 400


def select_chart(c, n=20):
    perm = np.random.default_rng(0).permutation(len(c.train))
    pick, skipped = [], []
    for i in perm:
        s = c.train[int(i)]
        if s["len"] > MAXLEN:
            skipped.append((int(i), s["len"])); continue
        if not os.path.exists(f"/Volumes/maxone/chartgen/raw/{s['md5']}.sng"):
            skipped.append((int(i), -1)); continue
        pick.append(int(i))
        if len(pick) == n: break
    return pick, skipped


def select_egmd(ic, n=20, min_len=2000):
    perm = np.random.default_rng(0).permutation(len(ic.train))
    pick, kits = [], set()
    for i in perm:
        s = ic.train[int(i)]
        if s["source"] != "egmd" or s["cond"] != "clean" or s["len"] < min_len or s["kit"] in kits: continue
        pick.append(int(i)); kits.add(s["kit"])
        if len(pick) == n: break
    return pick


class Net(nn.Module):
    """DrumPolicy forward with a configurable number of input channels. x: [B,T,84] or [B,T,C,84]."""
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
        B, C, T, F = h.shape
        h = h.permute(0, 2, 3, 1).reshape(B, T, F * C)
        for g in self.gru_layers: h, _ = g(h)
        return self.head(h)


def make_model(variant, dev):
    if variant in ("A", "E"):
        m = DrumPolicy(adtof_init=False); ck = torch.load("/Volumes/maxone/chartgen/checkpoints/sft_big.pt", map_location="cpu", weights_only=False)
        m.load_state_dict(ck["state_dict"]); return m.to(dev)
    if variant == "B":
        return DrumPolicy(adtof_init=True).to(dev)
    if variant == "C":
        m1 = DrumPolicy(adtof_init=False); ck = torch.load("/Volumes/maxone/chartgen/checkpoints/sft_big.pt", map_location="cpu", weights_only=False)
        m1.load_state_dict(ck["state_dict"])
        m = Net(in_ch=2)
        m.gru_layers = m1.gru_layers; m.head = m1.head
        for i in range(1, len(m1.cnn_blocks)): m.cnn_blocks[i] = m1.cnn_blocks[i]
        old = m1.cnn_blocks[0][0]; new = m.cnn_blocks[0][0]
        with torch.no_grad():
            new.weight.zero_(); new.weight[:, 0] = old.weight[:, 0]; new.bias.copy_(old.bias)
        # copy remaining (BN etc) of block 0
        for i, layer in enumerate(m1.cnn_blocks[0]):
            if i != 0: m.cnn_blocks[0][i] = layer
        return m.to(dev)
    if variant == "D":
        return Net(in_ch=1, filters=(64, 128), gru=(120, 120, 120)).to(dev)
    raise ValueError(variant)


def masked_bce(logits, y, mask, pw=4.0):
    l = torch.nn.functional.binary_cross_entropy_with_logits(logits, y, pos_weight=torch.full((N_CLASSES,), pw, device=logits.device), reduction="none")
    return (l * mask).sum() / mask.sum().clamp(min=1)


@torch.no_grad()
def predict_x(model, x, dev, chunk=6000, overlap=200):
    """x [T,84] or [T,2,84] float32 numpy -> probs [T,8]."""
    model.eval(); T = x.shape[0]; out = np.zeros((T, N_CLASSES), np.float32); s = 0
    while s < T:
        a, b = max(0, s - overlap), min(T, s + chunk + overlap)
        p = torch.sigmoid(model(torch.from_numpy(x[a:b]).unsqueeze(0).to(dev)))[0].float().cpu().numpy()
        out[s: min(T, s + chunk)] = p[s - a: s - a + min(chunk, T - s)]; s += chunk
    return out


def report(preds, th=None):
    th = tune_thresholds(preds) if th is None else th
    r = score(preds, th); cc = np.array(r["counts"])
    tp, ne, nr = cc.sum(0); P, R, F = prf(int(tp), int(ne), int(nr))
    r.update(thresholds=[float(t) for t in th], precision=P, recall=R,
             per_class_pr={n: [round(x, 3) for x in prf(*map(int, cc[i]))] for i, n in enumerate(CLASS_NAMES)},
             missed={n: int(cc[i][2] - cc[i][0]) for i, n in enumerate(CLASS_NAMES)},
             added={n: int(cc[i][1] - cc[i][0]) for i, n in enumerate(CLASS_NAMES)},
             n_ref={n: int(cc[i][2]) for i, n in enumerate(CLASS_NAMES)}, tp={n: int(cc[i][0]) for i, n in enumerate(CLASS_NAMES)})
    return r
