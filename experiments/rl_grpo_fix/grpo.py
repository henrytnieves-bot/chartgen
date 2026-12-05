"""Factorised GRPO for the pro-drums policy.

Differences from src/chartgen/rl.py (which gained nothing):
- Threshold-centred sampling: pi = sigmoid((logit - logit(th_c)) / tau), th_c tuned on TRAIN songs,
  so samples look like the decoded chart and exploration concentrates on sites near the threshold.
- Reward = first-order (linearised) decomposition of the micro F1 that we evaluate:
      dF1 ~ 2/(E+R) * (dTP - F/2 * dE)  ->  matched note +(1-F/2), unmatched note -F/2
  computed with the exact greedy 50 ms matcher on the whole crop (so double hits / competing
  candidates interact), plus playability penalties (kick re-hit < 70 ms, hand re-hit < 40 ms).
- Credit assignment: the reward is summed per (crop, class, W-frame window) and the advantage is a
  leave-one-out group baseline per (crop, class, window), applied only to that class's actions in
  that window (8 x n_windows independent advantages per crop instead of one).
- Bernoulli KL to the frozen SFT policy over all frames.
- Fast batched val prediction for in-loop evaluation; the harness predictor is used for the final numbers.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

sys.path.insert(0, "experiments")
from common import (Corpus, exp_dir, full_report, gpu_slot, logger, save_val_probs, val_preds,  # noqa: E402
                    write_result)
from chartgen.events import candidates  # noqa: E402
from chartgen.labels import N_CLASSES  # noqa: E402
from chartgen.model import load  # noqa: E402

NAME = os.environ.get("GRPO_NAME", "rl_grpo_fix")  # exp dir: logs, train_thresholds.npy, checkpoints
FPS = 100


# ---------------------------------------------------------------- fast val prediction
@torch.no_grad()
def fast_val_preds(model, corpus, device, chunk=3000, overlap=200, bs=8):
    model.eval()
    pieces = []  # (song_idx, s, a, b)
    feats = [corpus.song_feats(s) for s in corpus.val]
    for i, f in enumerate(feats):
        T = f.shape[0]
        s = 0
        while s < T:
            pieces.append((i, s, max(0, s - overlap), min(T, s + chunk + overlap)))
            s += chunk
    outs = [np.zeros((f.shape[0], N_CLASSES), np.float32) for f in feats]
    Lmax = chunk + 2 * overlap
    for k in range(0, len(pieces), bs):
        grp = pieces[k:k + bs]
        x = np.zeros((len(grp), Lmax, 84), np.float32)
        for j, (i, s, a, b) in enumerate(grp):
            x[j, : b - a] = feats[i][a:b]
        p = torch.sigmoid(model(torch.from_numpy(x).to(device))).float().cpu().numpy()
        for j, (i, s, a, b) in enumerate(grp):
            T = feats[i].shape[0]
            n = min(chunk, T - s)
            outs[i][s:s + n] = p[j, s - a: s - a + n]
    return [(o, corpus.ref(s)) for o, s in zip(outs, corpus.val)]


# ---------------------------------------------------------------- reward (numba)
@njit(cache=True)
def window_rewards(act, ref_t, ref_c, ref_off, W, edge, f_lin, beta_kick, beta_hand):
    """act: [G,B,L,C] bool. refs for crop b: ref_t/ref_c[ref_off[b]:ref_off[b+1]] (seconds, crop-relative).
    Returns R [G,B,C,nW] and stats [G,B,4] = (n_est, tp, kick_viol, hand_viol) over non-edge region."""
    G, B, L, C = act.shape
    nW = (L + W - 1) // W
    R = np.zeros((G, B, C, nW), np.float32)
    st = np.zeros((G, B, 4), np.float32)
    tol = 0.05 + 1e-9
    for g in range(G):
        for b in range(B):
            r0, r1 = ref_off[b], ref_off[b + 1]
            for c in range(C):
                # refs of class c (already sorted by time)
                nr = 0
                for k in range(r0, r1):
                    if ref_c[k] == c:
                        nr += 1
                rr = np.empty(nr, np.float64)
                nr = 0
                for k in range(r0, r1):
                    if ref_c[k] == c:
                        rr[nr] = ref_t[k]
                        nr += 1
                ne = 0
                for t in range(L):
                    if act[g, b, t, c]:
                        ne += 1
                et = np.empty(ne, np.int64)
                ne = 0
                for t in range(L):
                    if act[g, b, t, c]:
                        et[ne] = t
                        ne += 1
                matched = np.zeros(ne, np.bool_)
                i = 0
                j = 0
                while i < ne and j < nr:
                    d = et[i] / FPS - rr[j]
                    if abs(d) <= tol:
                        matched[i] = True
                        i += 1
                        j += 1
                    elif d < 0:
                        i += 1
                    else:
                        j += 1
                for i in range(ne):
                    t = et[i]
                    r = (1.0 - f_lin / 2.0) if matched[i] else (-f_lin / 2.0)
                    kv = 0.0
                    hv = 0.0
                    if i > 0:
                        gap = (et[i] - et[i - 1]) / FPS
                        if c == 0:
                            if gap >= 0.025 and gap < 0.07:
                                kv = 1.0
                        else:
                            if gap >= 0.025 and gap < 0.04:
                                hv = 1.0
                    r -= beta_kick * kv + beta_hand * hv
                    if t >= edge and t < L - edge:
                        R[g, b, c, t // W] += r
                        st[g, b, 0] += 1
                        st[g, b, 1] += 1.0 if matched[i] else 0.0
                        st[g, b, 2] += kv
                        st[g, b, 3] += hv
    return R, st


# ---------------------------------------------------------------- data
def sample_batch(corpus, rng, B, L, margin=0.2):
    xs, rt, rc, off = [], [], [], [0]
    for _ in range(B):
        s = corpus.train[int(rng.integers(len(corpus.train)))]
        a = int(rng.integers(0, max(1, s["len"] - L)))
        x, _, _ = corpus.crop(s, a, L)
        xs.append(x)
        t0 = a / FPS
        et, ep = s["expert_times"], s["expert_pads"]
        k = (et >= t0 - margin) & (et < t0 + L / FPS + margin)
        t = et[k] - t0
        c = ep[k].astype(np.int64)
        o = np.lexsort((t, c))  # sorted by class then time; per-class order is what matters
        rt.append(t[o]); rc.append(c[o]); off.append(off[-1] + int(k.sum()))
    return (torch.from_numpy(np.stack(xs)), np.concatenate(rt).astype(np.float64),
            np.concatenate(rc).astype(np.int64), np.array(off, np.int64))


def spec_augment(x, rng):
    x = x.clone()
    B, T, Fq = x.shape
    for b in range(B):
        if rng.random() < 0.5:
            w = int(rng.integers(2, 10))
            f0 = int(rng.integers(0, Fq - w))
            x[b, :, f0:f0 + w] = 0
        x[b] *= float(rng.uniform(0.85, 1.15))
    return x


def bern_kl(lp, lq):
    """KL(Bern(sigmoid lp) || Bern(sigmoid lq)) elementwise, from logits."""
    p = torch.sigmoid(lp)
    return p * (F.logsigmoid(lp) - F.logsigmoid(lq)) + (1 - p) * (F.logsigmoid(-lp) - F.logsigmoid(-lq))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--init", default="sft.pt")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--B", type=int, default=12)
    ap.add_argument("--L", type=int, default=800)
    ap.add_argument("--G", type=int, default=16)
    ap.add_argument("--W", type=int, default=100, help="window frames for advantage factorisation (0 = whole crop)")
    ap.add_argument("--per_class", type=int, default=1)
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl", type=float, default=0.1)
    ap.add_argument("--f_lin", type=float, default=0.85)
    ap.add_argument("--beta_kick", type=float, default=0.5)
    ap.add_argument("--beta_hand", type=float, default=0.3)
    ap.add_argument("--edge", type=int, default=20)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    log = logger(NAME)
    out = exp_dir(NAME)
    log(f"=== run {args.tag} {json.dumps(vars(args))}")
    corpus = Corpus()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    th_train = np.load(out / "train_thresholds.npy")  # tuned on 40 TRAIN songs (no val leakage)
    th_logit = torch.from_numpy(np.log(th_train / (1 - th_train))).float()
    device = "mps"
    W = args.W if args.W > 0 else args.L
    if not args.per_class:
        pass  # handled below by summing reward over classes

    with gpu_slot(log):
        policy, ck = load(args.init, device)
        ref = copy.deepcopy(policy).eval()
        for p in ref.parameters():
            p.requires_grad_(False)
        th_logit = th_logit.to(device)
        opt = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)

        def evaluate(step):
            t = time.time()
            preds = fast_val_preds(policy, corpus, device) if not args.smoke else \
                fast_val_preds(policy, _Sub(corpus, 3), device)
            r = full_report(preds)
            log(f"[{args.tag}] step {step} val f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} kick_speed "
                f"{r['kick_speed_per_100']:.2f} per_class {json.dumps(r['per_class'])} ({time.time() - t:.0f}s)")
            return r, preds

        best_r, best_preds = evaluate(0)
        best_step = 0
        hist = [{"step": 0, **{k: best_r[k] for k in ("f1", "honest_f1", "kick_speed_per_100")}}]
        t0 = time.time()
        acc: dict[str, list] = {}
        for step in range(1, args.steps + 1):
            policy.eval()  # BN frozen, no dropout: sampled policy == trained policy
            x, rt, rc, roff = sample_batch(corpus, rng, args.B, args.L)
            if args.aug:
                x = spec_augment(x, rng)
            x = x.to(device)
            logits = policy(x)  # [B,L,C]
            with torch.no_grad():
                ref_logits = ref(x)
            z = (logits - th_logit) / args.tau
            p_np = torch.sigmoid(logits).detach().float().cpu().numpy()
            cand = np.stack([candidates(pb) for pb in p_np])  # [B,L,C] on the policy's own probs
            pi = torch.sigmoid(z).detach().float().cpu().numpy()
            u = rng.random((args.G,) + pi.shape, dtype=np.float32)
            act = (u < pi[None]) & cand[None]  # [G,B,L,C]
            R, st = window_rewards(act, rt, rc, roff, W, args.edge, args.f_lin, args.beta_kick, args.beta_hand)
            if not args.per_class:
                R = np.repeat(R.sum(2, keepdims=True), N_CLASSES, axis=2)
            G = args.G
            A = R - (R.sum(0, keepdims=True) - R) / (G - 1)  # leave-one-out baseline per (b,c,window)
            nz = np.abs(A) > 1e-6
            scale = float(A[nz].std()) if nz.sum() > 10 else 1.0
            A = A / (scale + 1e-3)
            # broadcast window advantages to frames: [G,B,C,nW] -> [G,B,L,C]
            widx = np.minimum(np.arange(args.L) // W, A.shape[-1] - 1)
            Af = A[:, :, :, widx].transpose(0, 1, 3, 2)
            valid = cand.copy()
            valid[:, : args.edge] = False
            valid[:, args.L - args.edge:] = False
            coef_on = (Af * act).sum(0) * valid
            coef_off = (Af * (~act)).sum(0) * valid
            n_valid = max(1.0, float(valid.sum()))
            con = torch.from_numpy(coef_on.astype(np.float32)).to(device)
            coff = torch.from_numpy(coef_off.astype(np.float32)).to(device)
            pg = -(con * F.logsigmoid(z) + coff * F.logsigmoid(-z)).sum() / (G * n_valid)
            kl = bern_kl(logits, ref_logits).sum() / n_valid
            loss = pg + args.kl * kl
            opt.zero_grad()
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            ne, tp = st[..., 0].sum(), st[..., 1].sum()
            nref = sum(int(((rt[roff[b]:roff[b + 1]] >= args.edge / FPS) &
                            (rt[roff[b]:roff[b + 1]] < (args.L - args.edge) / FPS)).sum()) for b in range(args.B))
            for k, v in (("loss", loss.item()), ("kl", kl.item()), ("gn", float(gn)),
                         ("prec", tp / max(1, ne)), ("rec", tp / max(1, G * nref)),
                         ("kick_v100", 100 * st[..., 2].sum() / max(1, ne)), ("frac_nz", float(nz.mean())),
                         ("Rmean", float(R.sum((2, 3)).mean()))):
                acc.setdefault(k, []).append(v)
            if step % 20 == 0:
                msg = " ".join(f"{k}={np.mean(v):.4f}" for k, v in acc.items())
                log(f"[{args.tag}] step {step} {msg} ({(time.time() - t0) / step:.2f}s/step)")
                acc = {}
            if step % args.eval_every == 0 or step == args.steps:
                r, preds = evaluate(step)
                hist.append({"step": step, **{k: r[k] for k in ("f1", "honest_f1", "kick_speed_per_100")}})
                if r["honest_f1"] > best_r["honest_f1"] and not args.smoke:
                    best_r, best_preds, best_step = r, preds, step
                    save_val_probs(NAME, preds, f"{args.tag}_best")
                    torch.save({"state_dict": policy.state_dict(), "thresholds": np.array(r["thresholds"]),
                                "bias": ck.get("bias"), "val": r, "step": step, "args": vars(args)},
                               out / f"{args.tag}_best.pt")
                    log(f"  saved {args.tag}_best (honest {r['honest_f1']:.4f})")
                (out / f"{args.tag}_hist.json").write_text(json.dumps(hist, indent=1))
    log(f"[{args.tag}] done; best step {best_step} f1 {best_r['f1']:.4f} honest {best_r['honest_f1']:.4f}")
    (out / f"{args.tag}_summary.json").write_text(json.dumps({"best_step": best_step, "best": best_r,
                                                              "hist": hist, "args": vars(args)}, indent=1))


class _Sub:
    def __init__(self, c, n):
        self.val = c.val[:n]
        self.song_feats = c.song_feats
        self.ref = c.ref


if __name__ == "__main__":
    main()
