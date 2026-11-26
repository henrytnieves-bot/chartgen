"""Stage 2: RL fine-tuning with GRPO.

Policy: the SFT model's per-frame, per-class note probabilities.
Actions: at each candidate site (a local maximum of the policy's own activation),
place a note or not — a Bernoulli draw. A chart sample is the set of placed notes.
Reward: see rewards.py (human-chart F1 + drum-stem agreement - playability penalties).
Update: group-relative advantages over G samples of the same crop (no value net),
plus a closed-form Bernoulli KL to the frozen SFT reference to prevent drift.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import audio, config
from .dataset import load_example, offset_bias, ok_records, split_records
from .events import Events, candidates
from .model import load, save
from .rewards import RewardWeights, reward
from .train_sft import predict_songs, score, tune_thresholds


# ---------------------------------------------------------------- data
class CropSampler:
    def __init__(self, recs, bias, crop: int, seed: int = 0, unlabeled: list[dict] | None = None):
        self.recs, self.bias, self.crop = recs, bias, crop
        self.rng = np.random.default_rng(seed)
        self.cache: dict[str, dict] = {}
        self.unlabeled = unlabeled or []

    def _get(self, r):
        if r["md5"] not in self.cache:
            if len(self.cache) > 256:
                self.cache.pop(next(iter(self.cache)))
            self.cache[r["md5"]] = r["_data"] if "_data" in r else load_example(r, self.bias)
        return self.cache[r["md5"]]

    def sample(self, n: int):
        xs, envs, refs = [], [], []
        for _ in range(n):
            use_unl = self.unlabeled and self.rng.random() < 0.5
            r = self.unlabeled[self.rng.integers(len(self.unlabeled))] if use_unl else \
                self.recs[self.rng.integers(len(self.recs))]
            d = self._get(r)
            T = d["feats"].shape[0]
            s = int(self.rng.integers(0, max(1, T - self.crop)))
            x = d["feats"][s:s + self.crop].astype(np.float32)
            env = d["env"][s:s + self.crop].astype(np.float32)
            if x.shape[0] < self.crop:
                p = self.crop - x.shape[0]
                x, env = np.pad(x, ((0, p), (0, 0))), np.pad(env, (0, p))
            xs.append(x)
            envs.append(env)
            if "expert_times" in d:
                t0, t1 = s / config.FPS, (s + self.crop) / config.FPS
                sel = (d["expert_times"] >= t0) & (d["expert_times"] < t1)
                refs.append(Events(d["expert_times"][sel] - t0, d["expert_pads"][sel].astype(np.int8)))
            else:
                refs.append(None)
        return torch.from_numpy(np.stack(xs)), envs, refs


def prepare_unlabeled(folder: Path, log=print) -> list[dict]:
    """Separate + featurise every audio file in `folder` once (cached)."""
    cache = config.DATA_ROOT / "unlabeled"
    cache.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in audio.AUDIO_EXT:
            continue
        key = hashlib.md5(p.read_bytes()).hexdigest()
        f = cache / f"{key}.npz"
        if not f.exists():
            log(f"separating {p.name}")
            drums = audio.separate(audio.load_audio(p))["drums"].mean(0)
            np.savez_compressed(f, feats=audio.features(drums).astype(np.float16),
                                env=audio.onset_envelope(drums).astype(np.float16))
        z = np.load(f)
        out.append({"md5": "u_" + key, "_data": {"feats": z["feats"], "env": z["env"]}})
    return out


# ---------------------------------------------------------------- GRPO
def grpo_step(policy, ref_model, x, envs, refs, G: int, w: RewardWeights, kl_coef: float):
    logits = policy(x)  # [B, T, C]
    with torch.no_grad():
        ref_logits = ref_model(x)
    p = torch.sigmoid(logits)
    p_np = p.detach().cpu().numpy()
    cand = torch.from_numpy(np.stack([candidates(pb) for pb in p_np])).to(x.device)  # [B,T,C]
    n_cand = cand.sum(dim=(1, 2)).clamp(min=1).float()  # [B]

    a = torch.bernoulli(p.detach().unsqueeze(0).expand(G, *p.shape)) * cand  # [G,B,T,C]
    a_np = a.cpu().numpy().astype(bool)

    B = x.shape[0]
    R = np.zeros((G, B), dtype=np.float32)
    parts_acc: dict[str, list[float]] = {}
    for g in range(G):
        for b in range(B):
            t, c = np.nonzero(a_np[g, b])
            ev = Events(t / config.FPS, c.astype(np.int8)).sorted()
            R[g, b], parts = reward(ev, envs[b], refs[b], w)
            for k, v in parts.items():
                parts_acc.setdefault(k, []).append(v)
    Rt = torch.from_numpy(R).to(x.device)
    adv = (Rt - Rt.mean(0, keepdim=True)) / (Rt.std(0, keepdim=True) + 1e-4)  # group = samples of one crop

    logp_on = F.logsigmoid(logits).unsqueeze(0)
    logp_off = F.logsigmoid(-logits).unsqueeze(0)
    logp = ((a * logp_on + (1 - a) * logp_off) * cand).sum(dim=(2, 3)) / n_cand  # [G,B]
    pg_loss = -(adv * logp).mean()

    q = torch.sigmoid(ref_logits)
    kl = p * (torch.log(p + 1e-6) - torch.log(q + 1e-6)) + (1 - p) * (torch.log(1 - p + 1e-6) - torch.log(1 - q + 1e-6))
    kl = (kl * cand).sum(dim=(1, 2)) / n_cand
    loss = pg_loss + kl_coef * kl.mean()
    stats = {"reward": float(R.mean()), "kl": float(kl.detach().mean()), **{k: float(np.mean(v)) for k, v in parts_acc.items()}}
    return loss, stats


def selection_metric(s: dict) -> float:
    return s["f1"] - 0.005 * s["violations_per_100"]


def train_rl(init: str = "sft.pt", out: str = "rl.pt", steps: int = 2000, group: int = 8, batch: int = 8,
             lr: float = 2e-5, kl_coef: float = 0.05, unlabeled: Path | None = None, crop: int = 800,
             eval_every: int = 100, log=print) -> None:
    device = audio.best_device()
    policy, ck = load(init, device)
    ref_model = copy.deepcopy(policy).eval()
    for prm in ref_model.parameters():
        prm.requires_grad_(False)

    recs = ok_records()
    tr, va = split_records(recs)
    bias = ck.get("bias", offset_bias(tr))
    unl = prepare_unlabeled(unlabeled, log) if unlabeled else []
    sampler = CropSampler(tr, bias, crop, unlabeled=unl)
    w = RewardWeights()
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.0)

    preds = predict_songs(policy, va, bias, device)
    th = tune_thresholds(preds)
    best = score(preds, th)
    log(f"step 0 (SFT) val {json.dumps(best)}")
    save(policy, out, {"thresholds": th, "bias": bias, "val": best, "stage": "rl", "step": 0})

    t0 = time.time()
    for step in range(1, steps + 1):
        policy.eval()  # no dropout while acting; gradients still flow
        x, envs, refs = sampler.sample(batch)
        loss, st = grpo_step(policy, ref_model, x.to(device), envs, refs, group, w, kl_coef)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        if step % 10 == 0:
            log(f"step {step} " + " ".join(f"{k}={v:.4f}" for k, v in st.items()) + f" ({time.time() - t0:.0f}s)")
        if step % eval_every == 0 or step == steps:
            preds = predict_songs(policy, va, bias, device)
            th = tune_thresholds(preds)
            s = score(preds, th)
            log(f"step {step} val {json.dumps(s)}")
            if selection_metric(s) > selection_metric(best):
                best = s
                save(policy, out, {"thresholds": th, "bias": bias, "val": s, "stage": "rl", "step": step})
                log(f"  saved {out}")
