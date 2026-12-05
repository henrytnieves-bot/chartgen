"""On the 31 val songs: how many of the 'added' kicks (unmatched vs Expert ref) are within 50 ms of a kick2x (Expert+) note; kick/overall F1 with those removed. CPU."""
import sys, json, numpy as np
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "experiments/heur_opt")
from common import Corpus, decode_fast
from chartgen.events import Events, class_counts, match_count
D = '/Volumes/maxone/chartgen/aws/out/size/size'; c = Corpus(); V = c.val
print("val songs with kick2x:", sum(len(s.get("kick2x", [])) > 0 for s in V), "of", len(V), "; total kick2x notes", sum(len(s.get("kick2x", [])) for s in V), "; total ref kicks", sum(int((s["expert_pads"] == 0).sum()) for s in V))
def merge_both(P):
    P = P.copy(); P[:, 4] = 1 - (1 - P[:, 4]) * (1 - P[:, 6]); P[:, 6] = 0; P[:, 5] = 1 - (1 - P[:, 5]) * (1 - P[:, 7]); P[:, 7] = 0; return P
for n in ['w0.25_s0','w1_s0','w1_s1','w2_s0','w2_s1','w4_s0','w4_s1','w1_adtof_s0']:
    z = np.load(f'{D}/probs_{n}.npz'); th = np.array(json.load(open(f'{D}/eval_{n}.json'))['thresholds_merged'], np.float32)
    tot = np.zeros((8, 3), int); adj = np.zeros((8, 3), int); added = near = 0
    for i, s in enumerate(V):
        ev = decode_fast(merge_both(z[f'val_{i}'].astype(np.float32)), th)
        pads = np.where(np.asarray(s["expert_pads"]) == 6, 4, np.where(np.asarray(s["expert_pads"]) == 7, 5, s["expert_pads"])); pads = np.where(pads == 6, 4, pads)
        ref = Events(np.asarray(s["expert_times"], float), pads.astype(np.int8)); cc = class_counts(ev, ref); tot += cc
        e = np.sort(ev.times[ev.pads == 0]); rt = np.sort(ref.times[ref.pads == 0]); k2 = np.asarray(s.get("kick2x", []), float)
        dd = np.abs(e[:, None] - rt[None, :]).min(1) if len(rt) and len(e) else np.full(len(e), 9.)
        un = dd > 0.05; nr = (np.abs(e[:, None] - k2[None, :]).min(1) <= 0.05) if len(k2) and len(e) else np.zeros(len(e), bool)
        added += int(un.sum()); near += int((un & nr).sum()); keep = ~(un & nr); cc2 = cc.copy(); cc2[0] = (match_count(e[keep], rt), int(keep.sum()), len(rt)); adj += cc2
    f = lambda m: 2 * m[:, 0].sum() / (m[:, 1].sum() + m[:, 2].sum())
    k = lambda m: 2 * m[0, 0] / (m[0, 1] + m[0, 2])
    print(f"{n:<12} kick: est {tot[0][1]} ref {tot[0][2]} unmatched-est {added} of which near kick2x {near} | F1 {f(tot):.4f} kickF1 {k(tot):.4f} -> adjusted F1 {f(adj):.4f} kickF1 {k(adj):.4f}", flush=True)
