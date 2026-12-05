"""synthmask_kitmask: model, synthetic-mixture dataset and mask application (shared by train + candidate)."""
import json, os
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn
from scipy.signal import butter, sosfilt, fftconvolve

SR = 44100
NFFT, HOP, NB = 2048, 441, 1024
T_CROP = 256
LEN = (T_CROP - 1) * HOP
POOL = "/Volumes/maxone/chartgen/kitsep/synthmask/"
_WIN = {}


def stft(x):  # x [B,N] -> complex [B,1025,T]
    dev = x.device
    if dev not in _WIN: _WIN[dev] = torch.hann_window(NFFT, device=dev)
    return torch.stft(x, NFFT, HOP, window=_WIN[dev], center=True, return_complex=True)


def istft(X, n):
    dev = X.device
    if dev not in _WIN: _WIN[dev] = torch.hann_window(NFFT, device=dev)
    return torch.istft(X, NFFT, HOP, window=_WIN[dev], center=True, length=n)


def feat(mag, scale):  # mag [B,1025,T] -> [B,1,1024,T]
    return (torch.log10(mag[:, :NB] / scale[:, None, None] + 1e-3) / 3 + 1)[:, None]


def scale_of(mag):  # per-sample level reference (99.9th percentile of magnitudes)
    f = mag.flatten(1)
    f = f[:, :: max(1, f.shape[1] // 200000)]
    k = max(1, int(round(f.shape[1] * 0.001)))
    return f.topk(k, dim=1).values[:, -1].clamp_min(1e-6)


def cb(i, o, s=(1, 1)):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class KitMaskNet(nn.Module):
    """2D U-Net over (freq 1024, time) with a BiGRU bottleneck over time."""
    def __init__(s, c=(12, 24, 48, 64), g=128, nz=8):
        super().__init__()
        s.stem = nn.Sequential(nn.Conv2d(1, c[0], (5, 3), (2, 1), (2, 1), bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(inplace=True))   # 512
        s.e1 = cb(c[0], c[1], (2, 2))   # 256, T/2
        s.e2 = cb(c[1], c[2], (2, 2))   # 128, T/4
        s.e3 = cb(c[2], c[3], (2, 2))   # 64, T/8
        s.nz = nz
        s.red = nn.Conv2d(c[3], nz, 1)
        s.gru = nn.GRU(nz * 64, g, batch_first=True, bidirectional=True)
        s.back = nn.Linear(2 * g, nz * 64)
        s.u3 = nn.ConvTranspose2d(c[3] + nz, c[2], 2, 2); s.d3 = cb(2 * c[2], c[2])
        s.u2 = nn.ConvTranspose2d(c[2], c[1], 2, 2); s.d2 = cb(2 * c[1], c[1])
        s.u1 = nn.ConvTranspose2d(c[1], c[0], 2, 2); s.d1 = cb(2 * c[0], c[0])
        s.out = nn.Sequential(nn.ConvTranspose2d(c[0], 8, (2, 1), (2, 1)), nn.Conv2d(8, 1, 3, 1, 1))

    def forward(s, x):  # x [B,1,1024,T], T % 8 == 0 -> mask logits [B,1024,T]
        x0 = s.stem(x); x1 = s.e1(x0); x2 = s.e2(x1); x3 = s.e3(x2)
        B, _, Fq, T8 = x3.shape
        z = s.red(x3).permute(0, 3, 1, 2).reshape(B, T8, s.nz * Fq)
        z, _ = s.gru(z)
        z = s.back(z).reshape(B, T8, s.nz, Fq).permute(0, 2, 3, 1)
        y = s.d3(torch.cat([s.u3(torch.cat([x3, z], 1)), x2], 1))
        y = s.d2(torch.cat([s.u2(y), x1], 1))
        y = s.d1(torch.cat([s.u1(y), x0], 1))
        return s.out(y)[:, 0]


# ------------------------------------------------------------------ synthetic data
def rms_active(x):
    f = x[: len(x) // 441 * 441].reshape(-1, 441)
    e = (f ** 2).mean(1)
    if len(e) == 0 or not e.max() > 0: return 0.0
    return float(np.sqrt(e[e > e.max() * 1e-3].mean() + 1e-12))


def rand_eq(x, rng, depth=8.0):  # smooth random magnitude curve (dB) over frequency
    n = len(x); X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    pts = np.sort(rng.uniform(np.log(80), np.log(20000), 4)); g = rng.uniform(-depth, depth, 4)
    curve = np.interp(np.log(np.maximum(f, 20)), pts, g)
    return np.fft.irfft(X * 10 ** (curve / 20), n)


def lowpass(x, rng):
    return sosfilt(butter(2, rng.uniform(4000, 20000), "low", fs=SR, output="sos"), x)


def reverb(x, rng, wet=None):
    wet = rng.uniform(0.0, 0.35) if wet is None else wet
    if wet < 0.03: return x
    rt = rng.uniform(0.12, 0.9); t = np.arange(int(rt * SR)) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt); ir /= np.sqrt((ir ** 2).sum())
    return (1 - wet) * x + wet * fftconvolve(x, ir)[: len(x)]


def tonal_leak(n, rng):  # harmonic "other-instrument" leakage (non-kit)
    t = np.arange(n) / SR; y = np.zeros(n)
    for _ in range(rng.integers(1, 4)):
        f0 = np.exp(rng.uniform(np.log(55), np.log(800)))
        am = np.interp(t, np.sort(rng.uniform(0, n / SR, 4)), rng.uniform(0.2, 1, 4))
        for h in range(1, rng.integers(3, 9)):
            if f0 * h < 9000: y += am / h * np.sin(2 * np.pi * f0 * h * t + rng.uniform(0, 6))
    return y


class SynthSet(torch.utils.data.Dataset):
    """Returns (kit [LEN], nonkit [LEN]) float32 time signals; mix = kit + nonkit.  Deterministic per index when `fixed`."""
    def __init__(s, split, length, fixed=False, seed=0, p_real=0.0):
        s.km = json.load(open(POOL + "kit_pool.json")); s.pm = json.load(open(POOL + "perc_pool.json"))
        s._kit_a = s._perc_a = None
        nk, npc = len(s.km), len(s.pm)
        s.ki = [i for i in range(nk) if (i % 10 == 0) == (split == "val")]   # fixed 90/10 split of kit files and perc clips
        s.pi = [i for i in range(npc) if (i % 10 == 0) == (split == "val")]
        s.length, s.fixed, s.seed, s.p_real = length, fixed, seed, p_real
        s.ri = []
        if p_real > 0:
            s.rm = json.load(open(POOL + "real_pool.json"))
            s.ri = [i for i, m in enumerate(s.rm) if m["val"] == (split == "val")]
        s._rs = s._rk = None

    def __len__(s): return s.length

    @property
    def kit(s):  # lazily memory-mapped in each worker (never pickled)
        if s._kit_a is None: s._kit_a = np.load(POOL + "kit_pool.npy", mmap_mode="r")
        return s._kit_a

    @property
    def perc(s):
        if s._perc_a is None: s._perc_a = np.load(POOL + "perc_pool.npy", mmap_mode="r")
        return s._perc_a

    def _kit(s, rng):
        for _ in range(8):
            m = s.km[s.ki[rng.integers(len(s.ki))]]
            st = m["off"] + rng.integers(0, max(1, m["n"] - LEN))
            x = np.asarray(s.kit[st: st + LEN], np.float32)
            if len(x) == LEN and rms_active(x) > 0.01: break
        if len(x) < LEN: x = np.pad(x, (0, LEN - len(x)))
        return x

    def _perc(s, rng):
        c = np.asarray(s.perc[s.pi[rng.integers(len(s.pi))]], np.float32)
        st = rng.integers(0, len(c) - LEN)
        return c[st: st + LEN]

    def _real(s, rng):
        """real htdemucs drums stem segment (STAR re-synth kit + real music, optional percussion injected before Demucs): k = kit ref, nk = stem - k (+ extra synthetic perc)."""
        if s._rs is None:
            s._rs = np.load(POOL + "real_stems.npy", mmap_mode="r"); s._rk = np.load(POOL + "real_kits.npy", mmap_mode="r")
        for _ in range(10):
            j = s.ri[rng.integers(len(s.ri))]
            st = rng.integers(0, s._rs.shape[1] - LEN)
            k = np.asarray(s._rk[j, st: st + LEN], np.float32); x = np.asarray(s._rs[j, st: st + LEN], np.float32)
            if rms_active(k) > 0.003: break
        nk = x - k
        r = rms_active(k)
        if rng.random() < 0.4:   # extra synthetic percussion after Demucs
            p = s._perc(rng)
            if rng.random() < 0.8: p = rand_eq(p, rng, 8.0)
            rp = rms_active(p)
            if rp > 1e-5: nk = nk + p * (r / rp) * 10 ** (rng.uniform(-12, 6) / 20)
        g = rng.uniform(0.3, 2.0) / max(r, 1e-3) * 0.1
        return torch.from_numpy((k * g).astype(np.float32)), torch.from_numpy((nk * g).astype(np.float32))

    def __getitem__(s, i):
        rng = np.random.default_rng((s.seed, i) if s.fixed else None)
        if s.ri and rng.random() < s.p_real: return s._real(rng)
        k = s._kit(rng)
        k = k * rng.uniform(0.3, 1.5)
        if rng.random() < 0.7: k = rand_eq(k, rng, 6.0)
        if rng.random() < 0.4: k = reverb(k, rng)
        r = rms_active(k); nk = np.zeros(LEN)
        if r < 1e-4: k = s._kit(rng) * 0.5; r = max(rms_active(k), 1e-3)
        u = rng.random()
        if u < 0.78:
            for _ in range(1 if rng.random() < 0.6 else 2):
                p = s._perc(rng)
                if rng.random() < 0.8: p = rand_eq(p, rng, 8.0)
                if rng.random() < 0.5: p = lowpass(p, rng)
                p = reverb(p, rng) if rng.random() < 0.6 else p
                rp = rms_active(p)
                if rp < 1e-5: continue
                nk += p * (r / rp) * 10 ** (rng.uniform(-12, 6) / 20)
        if rng.random() < 0.3:  # tonal leakage as additional non-kit
            nk += tonal_leak(LEN, rng) * r * 10 ** (rng.uniform(-26, -8) / 20)
        if rng.random() < 0.3:  # broadband noise floor (non-kit)
            nk += rng.standard_normal(LEN) * r * 10 ** (rng.uniform(-45, -28) / 20)
        if u > 0.95 and rng.random() < 0.5: k = k * 0.0   # perc-only example: target all zero
        return torch.from_numpy(k.astype(np.float32)), torch.from_numpy(nk.astype(np.float32))


# ------------------------------------------------------------------ apply to audio
@torch.no_grad()
def predict_mask(net, mono, dev, chunk=1024, ctx=64):
    """mono [N] float32 numpy -> (complex STFT [1025,T] on cpu, mask [1024,T] numpy float32), chunked over time."""
    x = torch.from_numpy(mono).float()
    X = stft(x[None])[0]
    mag = X.abs()
    T = X.shape[1]
    sc = scale_of(mag[None])                                      # track-global level reference
    f = feat(mag[None], sc)                                       # [1,1,1024,T]
    out = np.zeros((NB, T), np.float32)
    step = chunk - 2 * ctx
    s = 0
    while s < T:
        a = max(0, s - ctx); b = min(T, s + step + ctx)
        seg = f[..., a:b]; L = seg.shape[-1]; pad = (-L) % 8
        if pad: seg = torch.cat([seg, seg[..., -1:].expand(-1, -1, -1, pad)], -1)
        m = torch.sigmoid(net(seg.to(dev)))[0, :, :L].float().cpu().numpy()
        e = min(T, s + step)
        out[:, s:e] = m[:, s - a: s - a + (e - s)]
        s = e
    return X, out


def refine_mask(m, gamma=1.0, floor=0.0, smooth=1, bins_smooth=1):
    from scipy.ndimage import uniform_filter
    if smooth > 1 or bins_smooth > 1: m = uniform_filter(m, size=(bins_smooth, smooth), mode="nearest")
    m = np.clip(m, 0, 1) ** gamma
    return np.maximum(m, floor)


def apply_mask(wav, net, dev, cfg, mask=None):
    """wav [C,N] float32 -> kit stem [C,N] (mono mask from the channel mean; same mask on every channel)."""
    C, N = wav.shape
    if mask is None:
        _, mask = predict_mask(net, wav.mean(0).astype(np.float32), dev)
    m = refine_mask(mask, **cfg)
    m = np.concatenate([m, m[-1:]], 0)
    mt = torch.from_numpy(m.astype(np.float32))
    out = []
    for c in range(C):
        Xc = stft(torch.from_numpy(wav[c].astype(np.float32))[None])[0]
        out.append(istft((Xc * mt)[None], N)[0].numpy())
    return np.stack(out).astype(np.float32)
