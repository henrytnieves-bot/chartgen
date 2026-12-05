import sys, numpy as np, collections
sys.path.insert(0, "experiments")
from common import Corpus, load_val_probs, full_report, decode_fast, score_events, tune_thresholds
from chartgen.labels import CLASS_NAMES
from chartgen.events import Events
c = Corpus()
preds = load_val_probs("base_sft", c)
th = tune_thresholds(preds)
evs = [decode_fast(p, th) for p, _ in preds]
# kick FPs near kick2x
fp = near2x = 0
for ev, (p, ref), s in zip(evs, preds, c.val):
    kt = ev.times[ev.pads == 0]; rk = ref.times[ref.pads == 0]; kx = s.get("kick2x", np.zeros(0))
    for t in kt:
        if len(rk) == 0 or np.min(np.abs(rk - t)) > .05:
            fp += 1
            if len(kx) and np.min(np.abs(kx - t)) < .03: near2x += 1
print("kick FP", fp, "near kick2x", near2x)
# kick NMS 70ms post-hoc
def nms_kick(ev, gap=.07):
    k = np.ones(len(ev), bool); idx = np.nonzero(ev.pads == 0)[0]
    last = None
    for i in idx:
        if last is not None and ev.times[i] - ev.times[last] < gap:
            if ev.probs[i] > ev.probs[last]: k[last] = False; last = i
            else: k[i] = False
        else: last = i
    return Events(ev.times[k], ev.pads[k], ev.probs[k])
r = score_events([nms_kick(e) for e in evs], [r for _, r in preds]); print("kick NMS", r["f1"], r["per_class"]["kick"])
# confusion: for each FP of class c, the class of a ref within 50ms not matched by same class
conf = np.zeros((8, 9), int)
for ev, (p, ref) in zip(evs, preds):
    for t, pc in zip(ev.times, ev.pads):
        same = ref.times[(ref.pads == pc) & (np.abs(ref.times - t) <= .05)]
        if len(same): continue
        oth = ref.pads[np.abs(ref.times - t) <= .05]
        if len(oth):
            for o in set(oth.tolist()): conf[pc, o] += 1
        else: conf[pc, 8] += 1
print("FP confusion rows=pred, cols=ref class within 50ms (+none)")
print(CLASS_NAMES + ["none"])
for i in range(8): print(CLASS_NAMES[i], conf[i])
