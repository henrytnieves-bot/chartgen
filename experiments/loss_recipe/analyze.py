import sys, numpy as np
sys.path.insert(0, "experiments")
from common import Corpus, load_val_probs, full_report, tune_thresholds, decode_fast, score_events
from chartgen.labels import CLASS_NAMES
from chartgen.events import playability_violations
c = Corpus()
for split, songs in (("train", c.train), ("val", c.val)):
    cnt = np.zeros(8, int); frames = 0; k2 = 0; k2in = 0
    for s in songs:
        cnt += np.bincount(s["expert_pads"].astype(int), minlength=8); frames += s["len"]
        kx = s.get("kick2x", np.zeros(0)); k2 += len(kx)
        kt = s["expert_times"][s["expert_pads"] == 0]
        if len(kx):
            k2in += sum(np.min(np.abs(kt - x)) < 0.005 for x in kx) if len(kt) else 0
    print(split, frames, dict(zip(CLASS_NAMES, cnt)), "frac", np.round(cnt / cnt.sum(), 4), "kick2x", k2, "kick2x-in-expert", k2in)
    # human kick speed
    viol = 0; n = 0
    for s in songs:
        kt = np.sort(s["expert_times"][s["expert_pads"] == 0]); d = np.diff(kt)
        viol += np.sum((d >= .025) & (d < .07)); n += len(s["expert_times"])
    print(" human kick<70ms per100", 100 * viol / n)
# mask stats
m = np.asarray(c.mask[:, 0]); print("kick mask zero frac", 1 - m.mean())
preds = load_val_probs("base_sft", c)
r = full_report(preds); print(r)
th = np.array(r["thresholds"])
# analyze kick double hits: what are the distances, which side matches
evs = [decode_fast(p, th) for p, _ in preds]
dd = []; matched = []
for ev, (p, ref) in zip(evs, preds):
    kt = ev.times[ev.pads == 0]; rk = ref.times[ref.pads == 0]
    d = np.diff(kt); idx = np.nonzero((d >= .025) & (d < .07))[0]
    for i in idx:
        a, b = kt[i], kt[i + 1]
        ma = np.min(np.abs(rk - a)) < .05 if len(rk) else False
        mb = np.min(np.abs(rk - b)) < .05 if len(rk) else False
        # are there two refs within?
        nref = np.sum((rk > a - .05) & (rk < b + .05))
        dd.append(b - a); matched.append((ma, mb, nref))
dd = np.array(dd); print("n kick doubles", len(dd), "dist hist", np.histogram(dd, bins=[.025, .03, .04, .05, .06, .07])[0])
import collections; print(collections.Counter(matched).most_common(10))
