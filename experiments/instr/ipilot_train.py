"""Instrument-supervised fine-tuning pilot. variant: control | merged | inst_sep | inst_all | inst_only | inst_all_os
Usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/ipilot_train.py <variant> [--steps 3000]
Chart crops: RAM-sized subset (one 30 s window per train song, relabel_subset.py), original labels, uniform song draw.
Instrument crops: icache train split, drawn by frames. Alternate steps (even: chart, odd: instrument) when both are used.
"""
import argparse, json, math, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np, torch
from common import gpu_slot
from chartgen.model import load, atomic_save
from chartgen.train_sft import spec_augment
from icache import ICache
from ipilot_common import *

ap = argparse.ArgumentParser(); ap.add_argument("variant"); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--os_crash", type=float, default=0.0,
    help="fraction of instrument crops centred (random offset) on a crash-family (g_cym) hit")
a = ap.parse_args(); V = a.variant
conds = {"inst_sep": ("sep",), "inst_all": ("sep", "clean"), "inst_only": ("sep", "clean"), "inst_all_os": ("sep", "clean")}.get(V, ())
use_chart = V not in ("inst_only",)
use_inst = bool(conds)
chart_merge = V in ("merged", "inst_sep", "inst_all", "inst_all_os")   # chart crops: merged-colour loss
dev = "mps"; L = 400
log = lambda m: print(time.strftime("%H:%M:%S"), V, m, flush=True)
log(f"args {vars(a)} conds={conds} use_chart={use_chart} chart_merge={chart_merge}")

if use_chart:
    SF = np.load(RELABEL / "sub_feats.npy"); SM = np.load(RELABEL / "sub_mask.npy"); SO = np.load(RELABEL / "sub_offs.npy")
    SY = np.load(RELABEL / "sub_y2_O.npy")
    log(f"chart subset {len(SO)} songs, {len(SF)} frames = {len(SF)/360000:.1f} h")
    def chart_crops(rng, n):
        xs, ys, ms = [], [], []
        for _ in range(n):
            o, l = SO[int(rng.integers(len(SO)))]; s = o + int(rng.integers(0, max(1, l - L))); e = min(s + L, o + l)
            x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
            x[:e-s] = SF[s:e]; y[:e-s] = SY[s:e] * 0.5; mk[:e-s] = SM[s:e]
            xs.append(x); ys.append(y); ms.append(mk)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))

if use_inst:
    ic = ICache()
    songs = [s for s in ic.train if s["cond"] in conds]
    n = sum(s["len"] for s in songs)
    IF = np.zeros((n, 84), np.float16); IY = np.zeros((n, 8), np.uint8); IM = np.zeros((n, 8), np.uint8)
    off = []; o = 0
    for s in songs:
        g = s["start"]; l = s["len"]
        IF[o:o+l] = ic.feats[g:g+l]; IY[o:o+l] = ic.y2[g:g+l]; IM[o:o+l] = ic.mask[g:g+l]; off.append(o); o += l
    lens = np.array([s["len"] for s in songs], np.float64); pr = lens / lens.sum()
    crash_hits = [(i, int(np.round(t * 100))) for i, s in enumerate(songs) for t, p in zip(s["expert_times"], s["expert_pads"]) if p == 7]
    log(f"instrument train songs {len(songs)} ({n/360000:.2f} h), crash hits {len(crash_hits)}")
    def inst_crops(rng, nb):
        xs, ys, ms = [], [], []
        for _ in range(nb):
            if a.os_crash > 0 and rng.random() < a.os_crash:
                i, f = crash_hits[int(rng.integers(len(crash_hits)))]
                st = max(0, min(songs[i]["len"] - L, f - int(rng.integers(20, L - 20))))
            else:
                i = int(rng.choice(len(songs), p=pr)); st = int(rng.integers(0, max(1, songs[i]["len"] - L)))
            s0 = off[i] + st; e = off[i] + min(songs[i]["len"], st + L); k = e - s0
            x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
            x[:k] = IF[s0:e]; y[:k] = IY[s0:e] * 0.5; mk[:k] = IM[s0:e]
            xs.append(x); ys.append(y); ms.append(mk)
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))

with gpu_slot(log):
    m, ck = load("sft_big.pt", dev)
    torch.manual_seed(0)
    crng = np.random.default_rng(0); irng = np.random.default_rng(1); arng = np.random.default_rng(2)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, s / 200) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
    run = {"chart": [0.0, 0], "inst": [0.0, 0]}; curve = []; t0 = time.time()
    for step in range(1, a.steps + 1):
        m.train()
        is_inst = use_inst and (not use_chart or step % 2 == 0)
        if is_inst:
            x, y, mk = inst_crops(irng, 16); mc, mt = False, True
        else:
            x, y, mk = chart_crops(crng, 16); mc, mt = chart_merge, chart_merge
        x = spec_augment(x, arng).to(dev); y, mk = y.to(dev), mk.to(dev)
        loss = loss_fn(m(x), y, mk, merge_cym=mc, merge_tom=mt)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step(); sched.step()
        k = "inst" if is_inst else "chart"; run[k][0] += loss.item(); run[k][1] += 1
        if step % 250 == 0:
            rec = {"step": step, "sec": round(time.time() - t0), **{f"{k}_loss": round(v[0] / max(1, v[1]), 4) for k, v in run.items() if v[1]}}
            curve.append(rec); log(json.dumps(rec)); run = {"chart": [0.0, 0], "inst": [0.0, 0]}
    sps = a.steps / (time.time() - t0)
    atomic_save({"state_dict": m.state_dict(), "variant": V, "steps": a.steps, "curve": curve, "steps_per_sec": sps}, OUT / f"{V}.pt")
    json.dump({"variant": V, "curve": curve, "steps_per_sec": sps, "total_sec": time.time() - t0}, open(OUT / f"train_{V}.json", "w"), indent=1)
    log(f"done {a.steps} steps, {sps:.2f} steps/s")
