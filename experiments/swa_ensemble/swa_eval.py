"""Average snapshot weights (SWA), recompute BN stats on train crops, evaluate on val, save probs + weights.
usage: swa_eval.py <tag> <device> <bn_batches> snap1.pt snap2.pt ..."""
import json, sys, time
sys.path.insert(0, "experiments")
import numpy as np, torch
from common import Corpus, exp_dir, full_report, gpu_slot, logger, save_val_probs, val_preds
from chartgen.model import DrumPolicy

tag, dev, nbn, paths = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
log = logger("swa_ensemble")
out = exp_dir("swa_ensemble")
c = Corpus()
sds = [torch.load(out / p if "/" not in p else p, map_location="cpu") for p in paths]
avg = {}
for k in sds[0]:
    if sds[0][k].dtype.is_floating_point:
        avg[k] = sum(sd[k] for sd in sds) / len(sds)
    else:
        avg[k] = sds[-1][k]
model = DrumPolicy(adtof_init=False)
model.load_state_dict(avg)


def run():
    model.to(dev)
    if nbn > 0:
        bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        for m in bns:
            m.reset_running_stats(); m.momentum = None
        model.train()
        rng = np.random.default_rng(7)
        with torch.no_grad():
            for _ in range(nbn):
                x, _, _ = c.random_crops(rng, 16, 400)
                model(x.to(dev))
        for m in bns:
            m.momentum = 0.1
    t = time.time()
    preds = val_preds(model, c, dev)
    r = full_report(preds)
    save_val_probs("swa_ensemble", preds, tag)
    torch.save({"state_dict": model.state_dict(), "thresholds": r["thresholds"], "members": paths}, out / f"{tag}.pt")
    log(f"SWA {tag} ({len(paths)} snaps, bn {nbn}): f1 {r['f1']:.4f} honest {r['honest_f1']:.4f} "
        f"{json.dumps(r['per_class'])} kick_speed {r['kick_speed_per_100']:.2f} ({time.time()-t:.0f}s)")


if dev == "mps":
    with gpu_slot(log):
        run()
else:
    torch.set_num_threads(4)
    run()
