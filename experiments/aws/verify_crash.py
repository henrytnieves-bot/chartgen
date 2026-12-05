"""Crash (green cym, class 7) / ride (blue cym, class 5) behaviour of the size-sweep models on the 31 val songs, native colours (only low toms merged),
using the thresholds_native_tomsmerged stored in eval_*.json (tuned on chart60). Also p at reference crash/ride onsets. CPU."""
import sys, json, numpy as np
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "experiments/heur_opt")
from common import Corpus, decode_fast
from chartgen.events import Events, class_counts
D = '/Volumes/maxone/chartgen/aws/out/size/size'
c = Corpus(); V = c.val
def merge_tom(P):
    P = P.copy(); P[:, 4] = 1 - (1 - P[:, 4]) * (1 - P[:, 6]); P[:, 6] = 0; return P
def remap(ev):
    p = np.where(np.asarray(ev.pads) == 6, 4, np.asarray(ev.pads)); return Events(np.asarray(ev.times, float), p.astype(np.int8))
R = [remap(c.ref(s)) for s in V]
print(f"{'model':<12} {'crash P':>7} {'R':>6} {'est/ref':>10} {'meanp@crash':>11} {'frac>.5':>7} | {'ride P':>6} {'R':>6} {'est/ref':>10} {'meanp@ride':>10}")
for n in ['w0.25_s0','w0.5_s0','w1_s0','w1_s1','w1_adtof_s0','w2_s0','w2_s1','w4_s0','w4_s1']:
    z = np.load(f'{D}/probs_{n}.npz'); th = np.array(json.load(open(f'{D}/eval_{n}.json'))['thresholds_native_tomsmerged'], np.float32)
    cc = np.zeros((8, 3), int); pc = []; pr = []
    for i, (s, r) in enumerate(zip(V, R)):
        P = merge_tom(z[f'val_{i}'].astype(np.float32)); ev = decode_fast(P, th); cc += class_counts(ev, r)
        for cl, acc in ((7, pc), (5, pr)):
            t = np.round(r.times[r.pads == cl] * 100).astype(int); t = t[(t > 0) & (t < len(P) - 1)]
            if len(t): acc.append(np.max([P[t - 1, cl], P[t, cl], P[t + 1, cl]], 0))
    pc = np.concatenate(pc); pr = np.concatenate(pr)
    f = lambda k: (cc[k][0] / max(cc[k][1], 1), cc[k][0] / max(cc[k][2], 1))
    (a, b), (e, g) = f(7), f(5)
    print(f"{n:<12} {a:7.3f} {b:6.3f} {cc[7][1]:>5}/{cc[7][2]:<5} {pc.mean():11.3f} {(pc > .5).mean():7.3f} | {e:6.3f} {g:6.3f} {cc[5][1]:>5}/{cc[5][2]:<5} {pr.mean():10.3f}  th7={th[7]:.2f} th5={th[5]:.2f}", flush=True)
