"""Fine-tune sft_big.pt on (relabelled) targets and evaluate. variant: start | control | A | B | C
Usage: CHARTGEN_CACHE=/Volumes/maxone/chartgen/cache_big CHARTGEN_GPU_SLOTS=2 uv run python experiments/instr/relabel_finetune.py <variant> [--steps 2500]
Thresholds are tuned on 40 TRAIN songs (seed 123, as big_run/sft.py) against the SAME labels the variant trained on.
"""
import argparse, json, math, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np, torch
from common import Corpus, gpu_slot, predict, tune_thresholds, score, decode_fast
from chartgen.events import Events
from chartgen.model import load, save
from chartgen.train_sft import masked_bce, spec_augment
import mdb, relabel_rules as rr

ap = argparse.ArgumentParser(); ap.add_argument("variant"); ap.add_argument("--steps", type=int, default=2500)
ap.add_argument("--lr", type=float, default=1e-4); a = ap.parse_args()
V = a.variant; rule = V if V in rr.RULES else None
dev = "mps"; log = lambda m: print(time.strftime("%H:%M:%S"), V, m, flush=True)
c = Corpus()
# training crops come from the RAM-sized subset (see relabel_subset.py); same windows for every variant
SF = np.load(rr.OUT / "sub_feats.npy"); SM = np.load(rr.OUT / "sub_mask.npy"); SO = np.load(rr.OUT / "sub_offs.npy")
SY = np.load(rr.OUT / f"sub_y2_{rule or 'O'}.npy")

def crops(rng, n, L=400):
    xs, ys, ms = [], [], []
    for _ in range(n):
        o, l = SO[int(rng.integers(len(SO)))]; a = o + int(rng.integers(0, max(1, l - L))); b = min(a + L, o + l)
        x = np.zeros((L, 84), np.float32); y = np.zeros((L, 8), np.float32); mk = np.zeros((L, 8), np.float32)
        x[:b-a] = SF[a:b]; y[:b-a] = SY[a:b] * 0.5; mk[:b-a] = SM[a:b]
        xs.append(x); ys.append(y); ms.append(mk)
    return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys)), torch.from_numpy(np.stack(ms))

def ref(s, r):
    return Events(s["expert_times"], (rr.RULES[r](s["expert_times"], s["expert_pads"]) if r else s["expert_pads"]).astype(np.int8))

with gpu_slot(log):
    m, ck = load("sft_big.pt", dev)
    if V != "start":
        torch.manual_seed(0); rng = np.random.default_rng(0)
        opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))
        run, t0 = 0.0, time.time()
        for step in range(1, a.steps + 1):
            m.train()
            x, y, mk = crops(rng, 16)
            x = spec_augment(x, rng).to(dev); y, mk = y.to(dev), mk.to(dev)
            loss = masked_bce(m(x), y, mk)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step(); sched.step(); run += loss.item()
            if step % 250 == 0:
                log(f"step {step} loss {run/250:.4f} ({time.time()-t0:.0f}s)"); run = 0.0
    # thresholds on 40 train songs
    pick = np.random.default_rng(123).choice(len(c.train), 40, replace=False)
    tr40 = [c.train[i] for i in pick]
    p40 = [predict(m, c.song_feats(s), dev) for s in tr40]
    th_rule = tune_thresholds([(p, ref(s, rule)) for p, s in zip(p40, tr40)])
    th_orig = tune_thresholds([(p, ref(s, None)) for p, s in zip(p40, tr40)])
    pv = [predict(m, c.song_feats(s), dev) for s in c.val]
    res = {"variant": V, "steps": 0 if V == "start" else a.steps, "thr_trained_labels": th_rule.tolist(), "thr_orig": th_orig.tolist()}
    rules_eval = [rule] if rule else []
    # val F1 vs original and vs each rule's relabelled labels, thresholds tuned on the matching labels of train40
    res["val_vs_original"] = score([(p, ref(s, None)) for p, s in zip(pv, c.val)], th_orig)
    res["val_vs_original_thr_trained_labels"] = score([(p, ref(s, None)) for p, s in zip(pv, c.val)], th_rule)
    if rule:
        res["val_vs_relabelled"] = score([(p, ref(s, rule)) for p, s in zip(pv, c.val)], th_rule)
    else:  # control / start scored against each rule's labels (thr from its own labels on train40)
        for r in rr.RULES:
            th_r = tune_thresholds([(p, ref(s, r)) for p, s in zip(p40, tr40)])
            res[f"val_vs_relabelled_{r}"] = score([(p, ref(s, r)) for p, s in zip(pv, c.val)], th_r)
    # MDB (sep): reporting only, thresholds = those tuned on train labels of this variant
    th = th_rule
    res["mdb_sep"] = mdb.score({t.name: decode_fast(predict(m, t.feats, dev), th) for t in mdb.tracks("sep")}, "sep")
    print(mdb.summary(V, res["mdb_sep"]))
    if V != "start":
        save(m, str(rr.OUT / f"ft_{V}.pt"), {"thresholds": th_rule.astype(np.float32), "bias": c.bias, "stage": "relabel_ft", "variant": V})
(rr.OUT / f"res_{V}.json").write_text(json.dumps(res, indent=1, default=float))
log("done")
