"""rl_dense: RL fine-tune of sft.pt with DENSE PER-DECISION credit (and a matched extra-SFT control).

Action sites: candidate peaks (local maxima of the policy's own probabilities, exactly as decode builds them).
Decision policy (matches the evaluated behaviour): place a note at site s of class c with probability
    q_s = sigmoid((z_s - logit(th_c)) / tau)
so tau -> 0 recovers deterministic threshold decoding. th_c is tuned on TRAIN songs (no val leakage).

Per-site reward, computed against the human chart with the same greedy 50 ms matching as the metric:
    placed & matched (TP)            +1
    placed & unmatched (FP)          -c_fp
    placed & same-pad re-hit         -c_play   (kick < 70 ms, hand < 40 ms; the human rate is ~0)
    not placed, but the site is the designated (highest-p) candidate of a human note left unmatched: -c_miss
    kick sites at Expert+ double-kick notes: neutral (they are masked in SFT too)
Modes
    expected: zero-variance exact gradient of sum_s q_s * (r1_s - r0_s), where r1/r0 are one-site counterfactual
              rewards given every other site at its decoded (deterministic) decision.
    sampled : real policy gradient. G joint samples of all sites, actual decode (resolve_conflicts) + matching per
              sample, per-site reward, per-site leave-one-out baseline over the G samples.
    sft     : matched control = more SFT steps (masked BCE, spec-augment, train mode), same lr/steps/eval.
Regularisers: Bernoulli KL to frozen sft.pt at candidate sites (kl), optional BCE anchor on the same crops (bce).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time

sys.path.insert(0, "experiments")

import numpy as np
import torch
import torch.nn.functional as F

from common import (Corpus, exp_dir, full_report, gpu_slot, logger, save_val_probs, tune_thresholds, val_preds,
                    write_result, predict)
from chartgen import config
from chartgen.events import Events, candidates, resolve_conflicts
from chartgen.labels import N_CLASSES, Pad
from chartgen.model import load
from chartgen.train_sft import masked_bce, spec_augment

NAME = "rl_dense"
FPS = config.FPS
TOL = 0.05


# ---------------------------------------------------------------- data
def sample_crops(corpus, rng, n, L):
    xs, ys, ms, refs = [], [], [], []
    for _ in range(n):
        s = corpus.train[int(rng.integers(len(corpus.train)))]
        a = int(rng.integers(0, max(1, s["len"] - L)))
        x, y, m = corpus.crop(s, a, L)
        t0, t1 = a / FPS - 0.1, (a + L) / FPS + 0.1
        et, ep = s["expert_times"], s["expert_pads"]
        sel = (et >= t0) & (et < t1)
        k2 = s["kick2x"]
        k2 = k2[(k2 >= t0) & (k2 < t1)] - a / FPS
        xs.append(x); ys.append(y); ms.append(m)
        refs.append((et[sel] - a / FPS, ep[sel].astype(np.int64), k2))
    return (torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms)), refs)


# ---------------------------------------------------------------- per-site rewards
def greedy_match(est, ref, tol=TOL):
    """Same two-pointer greedy as chartgen.events.match_count, returning est->ref index (-1 = unmatched).
    est, ref must be sorted."""
    me = np.full(len(est), -1, np.int64)
    i = j = 0
    while i < len(est) and j < len(ref):
        d = est[i] - ref[j]
        if abs(d) <= tol:
            me[i] = j
            i += 1
            j += 1
        elif d < 0:
            i += 1
        else:
            j += 1
    return me


SPEED = {int(Pad.KICK): 0.07}  # others 0.04


def class_cf_rewards(ts, ps, placed, rt, k2x, c, cfg):
    """One crop, one class. ts: site times (s, sorted), ps: probs, placed: bool (kept after resolve),
    rt: sorted ref times of class c. Returns (r1, r0, valid): reward if site placed / not placed given all
    other sites as in `placed`."""
    n = len(ts)
    r1 = np.zeros(n, np.float32)
    r0 = np.zeros(n, np.float32)
    valid = np.ones(n, bool)
    if n == 0:
        return r1, r0, valid
    near = np.abs(ts[:, None] - rt[None, :]) <= TOL if len(rt) else np.zeros((n, 0), bool)  # [n, R]
    # designated site per ref note: highest-p candidate within tol
    desig = np.full(len(rt), -1, np.int64)
    if len(rt):
        pm = np.where(near, ps[:, None], -1.0)
        desig = np.where(near.any(0), pm.argmax(0), -1)
    pidx = np.nonzero(placed)[0]
    me = greedy_match(ts[pidx], rt)
    site_match = np.full(n, -1, np.int64)
    site_match[pidx] = me
    ref_matched = np.zeros(len(rt), bool)
    ref_matched[me[me >= 0]] = True
    # same-pad re-hit penalty against other placed sites
    win = SPEED.get(c, 0.04)
    pt = ts[pidx]
    pen = np.zeros(n, np.float32)
    if len(pt):
        dd = np.abs(ts[:, None] - pt[None, :])
        close = (dd < win) & (dd > 1e-6)
        pen = cfg.c_play * close.any(1).astype(np.float32)
    for s in range(n):
        if placed[s]:
            if site_match[s] >= 0:
                r1[s] = 1.0 - pen[s]
                r0[s] = -cfg.c_miss
            else:
                r1[s] = -cfg.c_fp - pen[s]
        else:
            un = near[s] & ~ref_matched
            if un.any():
                if (desig[un] == s).any():
                    r1[s] = 1.0 - pen[s]
                    r0[s] = -cfg.c_miss
                else:
                    valid[s] = False  # neighbour peak of an unmatched note: neutral
            else:
                r1[s] = -cfg.c_fp - pen[s]
    if c == int(Pad.KICK) and len(k2x):
        nk = (np.abs(ts[:, None] - k2x[None, :]) <= 0.03).any(1)
        valid &= ~nk
    return r1, r0, valid


def crop_rewards(sites_t, sites_c, sites_p, act, ref, L, cfg):
    """sites_*: arrays for one crop (frame index, class, prob). act: bool array of actions.
    Applies resolve_conflicts to placed notes (= decoded behaviour), then per-class cf rewards.
    Returns r_actual (reward of the taken action), r1, r0, valid."""
    rt_all, rp_all, k2x = ref
    n = len(sites_t)
    kept = np.zeros(n, bool)
    if act.any():
        ia = np.nonzero(act)[0]
        ev = Events(sites_t[ia] / FPS, sites_c[ia].astype(np.int8), sites_p[ia] + 1e-9 * ia)  # unique probs
        o = np.lexsort((ev.pads, ev.times))
        ia = ia[o]
        ev = Events(ev.times[o], ev.pads[o], ev.probs[o])
        rv = resolve_conflicts(ev)
        # map kept events back to sites by (time, pad, prob)
        keyset = set(zip(np.round(rv.times * FPS).astype(int).tolist(), rv.pads.tolist()))
        for k in ia:
            if (int(sites_t[k]), int(sites_c[k])) in keyset:
                kept[k] = True
    r1 = np.zeros(n, np.float32); r0 = np.zeros(n, np.float32); valid = np.zeros(n, bool)
    for c in range(N_CLASSES):
        idx = np.nonzero(sites_c == c)[0]
        if len(idx) == 0:
            continue
        idx = idx[np.argsort(sites_t[idx], kind="stable")]
        rt = np.sort(rt_all[rp_all == c])
        a, b, v = class_cf_rewards(sites_t[idx] / FPS, sites_p[idx], kept[idx], rt, k2x, c, cfg)
        r1[idx], r0[idx], valid[idx] = a, b, v
    edge = (sites_t >= 5) & (sites_t < L - 5)
    valid &= edge
    # a placed note removed by resolve_conflicts is effectively "not placed"
    ract = np.where(kept, r1, r0)
    return ract, r1, r0, valid, kept


# ---------------------------------------------------------------- losses
def bern_kl(z, zr):
    p, q = torch.sigmoid(z), torch.sigmoid(zr)
    return p * (F.logsigmoid(z) - F.logsigmoid(zr)) + (1 - p) * (F.logsigmoid(-z) - F.logsigmoid(-zr))


def rl_step(policy, ref_model, x, refs, zt, cfg, rng, dev):
    policy.eval()
    z = policy(x)  # [B, L, C]
    with torch.no_grad():
        zr = ref_model(x)
    p = torch.sigmoid(z).detach().float().cpu().numpy()
    B, L, C = p.shape
    zt_np = zt.cpu().numpy()
    gb, gt, gc, R1, R0, VAL, ACT, ADV = [], [], [], [], [], [], [], []
    stats = {"tp": 0, "fp": 0, "nref": 0, "kick_dup": 0}
    for b in range(B):
        cm = candidates(p[b])
        t, c = np.nonzero(cm)
        pp = p[b, t, c]
        u = (np.log(pp / (1 - pp + 1e-7) + 1e-12) - zt_np[c]) / cfg.tau
        q = 1 / (1 + np.exp(-u))
        det = pp >= 1 / (1 + np.exp(-zt_np[c]))
        _, r1, r0, valid, kept = crop_rewards(t, c, pp, det, refs[b], L, cfg)
        # train-time decoded-chart stats (inner region)
        inner = (t >= 5) & (t < L - 5)
        stats["tp"] += int(((r1 > 0) & kept & inner).sum())
        stats["fp"] += int(((r1 < 0) & kept & inner).sum())
        if cfg.mode == "expected":
            delta = np.where(valid, r1 - r0, 0.0)
            ADV.append(delta.astype(np.float32)); ACT.append(np.zeros(len(t), np.float32))
        else:
            G = cfg.G
            a = rng.random((G, len(t))) < q[None, :]
            rs = np.zeros((G, len(t)), np.float32)
            for g in range(G):
                ract, _, _, _, kg = crop_rewards(t, c, pp, a[g], refs[b], L, cfg)
                rs[g] = ract  # a sampled note removed by resolve_conflicts earns the not-placed reward
            loo = (rs.sum(0, keepdims=True) - rs) / max(1, G - 1)
            adv = np.where(valid[None, :], rs - loo, 0.0)
            ADV.append(adv.T.astype(np.float32)); ACT.append(a.T.astype(np.float32))  # [n, G]
        gb.append(np.full(len(t), b)); gt.append(t); gc.append(c); VAL.append(valid)
    gb, gt, gc = (torch.from_numpy(np.concatenate(v)).to(dev) for v in (gb, gt, gc))
    adv = torch.from_numpy(np.concatenate(ADV)).to(dev)
    act = torch.from_numpy(np.concatenate(ACT)).to(dev)
    n_sites = max(1, len(gb))
    zs = z[gb, gt, gc]
    us = (zs - zt[gc]) / cfg.tau
    if cfg.mode == "expected":
        pg = -(torch.sigmoid(us) * adv).sum() / n_sites
    else:
        lp = act * F.logsigmoid(us)[:, None] + (1 - act) * F.logsigmoid(-us)[:, None]
        pg = -(adv * lp).sum() / (n_sites * cfg.G)
    kl = bern_kl(zs, zr[gb, gt, gc]).mean()
    kl_all = bern_kl(z, zr).mean()
    loss = cfg.pg_w * pg + cfg.kl * kl + cfg.kl_all * kl_all
    stats.update(pg=float(pg), kl=float(kl), kl_all=float(kl_all), sites=n_sites,
                 pos=float((adv > 0).float().mean()))
    return loss, stats


# ---------------------------------------------------------------- main
def train_thresholds(corpus, model, log, n=24):
    p = exp_dir(NAME) / "th_train.json"
    if p.exists():
        return np.array(json.loads(p.read_text()), np.float32)
    rng = np.random.default_rng(123)
    songs = [corpus.train[i] for i in rng.choice(len(corpus.train), n, replace=False)]
    preds = val_preds(model, corpus, "mps", songs=songs)
    th = tune_thresholds(preds)
    p.write_text(json.dumps([float(v) for v in th]))
    log(f"train-tuned thresholds {th.tolist()}")
    return th


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--mode", choices=["expected", "sampled", "sft"], required=True)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--crop", type=int, default=400)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--c_fp", type=float, default=1.0)
    ap.add_argument("--c_miss", type=float, default=0.5)
    ap.add_argument("--c_play", type=float, default=1.0)
    ap.add_argument("--pg_w", type=float, default=1.0)
    ap.add_argument("--kl", type=float, default=0.05)
    ap.add_argument("--kl_all", type=float, default=0.0)
    ap.add_argument("--bce", type=float, default=0.0, help="BCE anchor weight (separate train-mode forward)")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    cfg = ap.parse_args()
    log = logger(NAME)
    log(f"=== {cfg.variant}: {vars(cfg)}")
    corpus = Corpus()
    out = exp_dir(NAME)
    dev = "mps"
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    with gpu_slot(log):
        policy, ck = load("sft.pt", dev)
        ref_model = copy.deepcopy(policy).eval()
        for prm in ref_model.parameters():
            prm.requires_grad_(False)
        th_train = train_thresholds(corpus, policy, log)
        zt = torch.tensor(np.log(th_train / (1 - th_train)), dtype=torch.float32, device=dev)
        opt = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, weight_decay=0.0)
        eval_songs = corpus.val[:3] if cfg.smoke else None
        history = []
        best = {"f1": -1}
        if cfg.smoke:
            best = {"f1": -1}
        else:
            from common import load_val_probs
            r0 = full_report(load_val_probs("base_sft", corpus))
            best = {**r0, "step": 0}
            history.append({"step": 0, "f1": r0["f1"], "honest_f1": r0["honest_f1"]})
            log(f"step 0 (sft.pt) f1 {r0['f1']:.4f} honest {r0['honest_f1']:.4f}")
        t0 = time.time()
        acc: dict[str, float] = {}
        for step in range(1, cfg.steps + 1):
            loss = torch.zeros((), device=dev)
            st = {}
            if cfg.mode == "sft" or cfg.bce > 0:
                policy.train()
                x, y, m, _ = sample_crops(corpus, rng, cfg.batch, 400)
                x = spec_augment(x, rng)
                lb = masked_bce(policy(x.to(dev)), y.to(dev), m.to(dev))
                loss = loss + (1.0 if cfg.mode == "sft" else cfg.bce) * lb
                st["bce"] = float(lb)
            if cfg.mode != "sft":
                x, _, _, refs = sample_crops(corpus, rng, cfg.batch, cfg.crop)
                lr_, s2 = rl_step(policy, ref_model, x.to(dev), refs, zt, cfg, rng, dev)
                loss = loss + lr_
                st.update(s2)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            for k, v in st.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            if step % 20 == 0 or cfg.smoke:
                n = 1 if cfg.smoke else 20
                msg = " ".join(f"{k}={v / n:.4f}" for k, v in acc.items() if k not in ("tp", "fp"))
                if "tp" in acc:
                    msg += f" trainP={acc['tp'] / max(1, acc['tp'] + acc['fp']):.4f}"
                log(f"[{cfg.variant}] step {step} {msg} ({(time.time() - t0) / step:.2f}s/step)")
                acc = {}
            if step % cfg.eval_every == 0 or step == cfg.steps:
                te = time.time()
                preds = val_preds(policy, corpus, dev, songs=eval_songs)
                r = full_report(preds)
                history.append({"step": step, "f1": r["f1"], "honest_f1": r["honest_f1"],
                                "kick_speed_per_100": r["kick_speed_per_100"]})
                log(f"[{cfg.variant}] step {step} VAL f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} "
                    f"kick_speed {r['kick_speed_per_100']:.2f} per_class {r['per_class']} ({time.time() - te:.0f}s)")
                if not cfg.smoke and r["f1"] > best["f1"]:
                    best = {**r, "step": step}
                    save_val_probs(NAME, preds, cfg.variant)
                    torch.save({"state_dict": policy.state_dict(), "thresholds": np.array(r["thresholds"]),
                                "bias": ck.get("bias"), "val": r, "step": step, "cfg": vars(cfg)},
                               out / f"{cfg.variant}.pt")
                    log(f"  new best for {cfg.variant} (saved)")
                (out / f"result_{cfg.variant}.json").write_text(
                    json.dumps({"variant": cfg.variant, "cfg": vars(cfg), "best": best, "history": history},
                               indent=2, default=float))
        log(f"=== {cfg.variant} done: best f1 {best['f1']:.4f} honest {best.get('honest_f1', 0):.4f} "
            f"@ step {best.get('step')} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
