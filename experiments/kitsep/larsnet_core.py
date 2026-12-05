"""LarsNet (polimi-ispl, CC BY-NC 4.0) kit-component masks + configurable re-sum.  CPU, one UNet in memory at a time.

Masks for the 5 stems are computed on 512-frame STFT segments (n_fft 4096, hop 1024) with 50% overlap and a window crossfade,
cached on disk by the hash of the input drum stem.  `resum(...)` then builds the kit-only output from the cached masks with the
tunable knobs (sharpen exponent, threshold, per-stem gains, coverage gate, ...).
"""
import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/Volumes/maxone/chartgen/kitsep")
LDIR = ROOT / "larsnet"
WDIR = ROOT / "larsnet_weights"
CACHE = ROOT / "larsnet_cache"
STEMS = ["kick", "snare", "toms", "hihat", "cymbals"]
sys.path.insert(0, str(LDIR))
SEG, HOP_SEG = 512, 256


def _hash(x: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(x, np.float32).tobytes()).hexdigest()[:16]


def _utils():
    from unet import UNetUtils
    return UNetUtils(device="cpu")


def stft(x: np.ndarray):
    u = _utils()
    t = torch.from_numpy(np.ascontiguousarray(x, np.float32))
    S = u.batch_stft(t, return_complex=True)  # [C,F,T]
    return S.abs(), S.angle(), u


def compute_masks(x: np.ndarray, log=print) -> np.ndarray:
    """x [2,N] -> masks float16 [5,2,2049,T] (one UNet at a time, batches of <=3 segments)."""
    from unet import UNet
    torch.set_num_threads(3)
    mag, _, u = stft(x)
    C, Fb, T = mag.shape
    starts = list(range(0, max(1, T - SEG + HOP_SEG), HOP_SEG))
    Tpad = starts[-1] + SEG
    magp = torch.nn.functional.pad(mag, (0, Tpad - T))
    win = torch.hann_window(SEG + 2, periodic=False)[1:-1].clamp_min(1e-3)
    out = np.zeros((len(STEMS), C, Fb, T), np.float16)
    for si, stem in enumerate(STEMS):
        net = UNet(input_size=(2, 2048, SEG), device="cpu")
        ck = torch.load(str(WDIR / f"pretrained_{stem}_unet.pth"), map_location="cpu", weights_only=True)
        net.load_state_dict(ck["model_state_dict"]); net.eval()
        acc = torch.zeros(C, 2048, Tpad); wsum = torch.zeros(Tpad)
        with torch.no_grad():
            for b in range(0, len(starts), 3):
                ss = starts[b:b + 3]
                seg = torch.stack([magp[:, :2048, s:s + SEG] for s in ss])  # [B,2,2048,512]
                m = net.produce_mask(seg)
                for k, s in enumerate(ss):
                    acc[:, :, s:s + SEG] += m[k] * win
                    wsum[s:s + SEG] += win
        m = (acc / wsum.clamp_min(1e-6))[:, :, :T]
        out[si, :, :2048] = m.numpy().astype(np.float16)
        del net, ck, acc
        log(f"  larsnet mask {stem} done")
    return out


def masks_cached(x: np.ndarray, log=print):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"masks_{_hash(x)}.npy"
    if f.exists():
        return np.load(f)
    m = compute_masks(x, log)
    np.save(f, m)
    return m


DEFAULT = dict(p=1.0, tau=None, gains=[1, 1, 1, 1, 1], clip=False, mode="sum", wiener_a=1.0,
               gate_lo=None, gate_hi=None, gate_band=(150.0, 12000.0), gate_smooth=3, gate_stems=None)


def resum(x: np.ndarray, masks: np.ndarray, cfg: dict, return_stems=False):
    """Kit-only output = sum of the (sharpened, gained) stems; optional coverage gate.  x [2,N] drum stem."""
    c = {**DEFAULT, **cfg}
    mag, phase, u = stft(x)
    N = x.shape[1]
    m = torch.from_numpy(masks.astype(np.float32))  # [5,2,F,T]
    g = torch.tensor(c["gains"], dtype=torch.float32).view(-1, 1, 1, 1)
    if c["tau"] is not None:  # soft threshold: below tau -> 0, rescale above so 1 stays 1 (scalar or per-stem list)
        tau = torch.tensor(c["tau"] if isinstance(c["tau"], list) else [c["tau"]] * 5, dtype=torch.float32).view(-1, 1, 1, 1)
        m = ((m - tau) / (1 - tau)).clamp_min(0)
    if c["p"] != 1.0 and c["p"] != [1.0] * 5:
        p = torch.tensor(c["p"] if isinstance(c["p"], list) else [c["p"]] * 5, dtype=torch.float32).view(-1, 1, 1, 1)
        m = m ** p
    m = m * g
    if c["mode"] == "wiener":  # Wiener-style split of the claimed energy, scaled by coverage so unclaimed energy is still dropped
        a = c["wiener_a"]
        pw = (m * mag[None]) ** a
        tot = pw.sum(0, keepdim=True)
        cov = m.sum(0, keepdim=True).clamp(0, 1)
        eff = (pw / (tot + 1e-7) * cov).sum(0)
    else:
        eff = m.sum(0)
    if c["clip"]:
        eff = eff.clamp(0, 1)
    if c["gate_lo"] is not None:
        fr = torch.fft.rfftfreq(4096, 1 / 44100)
        band = ((fr >= c["gate_band"][0]) & (fr <= c["gate_band"][1])).float().view(1, -1, 1)
        ein = ((mag ** 2) * band).sum((0, 1))
        eout = (((mag * eff.clamp(0, 1)) ** 2) * band).sum((0, 1))
        cov = (eout / (ein + 1e-9))
        k = c["gate_smooth"]
        if k > 1:
            cov = torch.nn.functional.avg_pool1d(cov.view(1, 1, -1), k, 1, k // 2, count_include_pad=False).view(-1)
        gate = ((cov - c["gate_lo"]) / max(1e-6, c["gate_hi"] - c["gate_lo"])).clamp(0, 1)
        # frames with negligible input energy keep gain 1 (nothing to gate)
        gate = torch.where(ein < ein.max() * 1e-7, torch.ones_like(gate), gate)
        eff = eff * gate.view(1, 1, -1)
    y = u.batch_istft(mag * eff, phase, trim_length=N)
    y = y.numpy().astype(np.float32)
    if return_stems:
        st = {STEMS[i]: u.batch_istft(mag * m[i], phase, trim_length=N).numpy().astype(np.float32) for i in range(len(STEMS))}
        return y, st
    return y
