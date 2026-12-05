"""Per-hit table for every detected HH / CY peak with features + ref lane label. usage: r1_cymbals_feats.py <split> [n]"""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import HH, CY, BD, SD
OUT = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_cymbals/"
COLS = ["song", "t", "src", "ref_lane", "base_lane", "aHH", "aCY", "cen", "hi_frac", "decay", "jump", "n_cy1", "n_hh1", "n_cy4", "n_hh4",
        "gap_prev_cy", "gap_prev_any", "ioi_reg", "kick_near", "snare_near", "flux", "n_ref_cym_ctx"]
def near(x, t, w): return int(len(x) and np.min(np.abs(x - t)) <= w)
def run(split, n=None):
    rows = []
    with kit.cpu_slots(1):
        for si, s in enumerate(kit.songs(split, n)):
            a = s.blind(); ref = s.ref
            h = base.detect(a)
            cym = base.cymbals(a, h)
            rm = np.isin(ref.pads, [3, 5, 7]); rt, rp = ref.times[rm], ref.pads[rm]
            o = np.argsort(rt); rt, rp = rt[o], rp[o]
            act, F = a.act, a.feats
            lf = np.log10(np.arange(84) * 0 + 1)
            freqs = 20 * 2 ** (np.arange(84) / 12)
            hh, cy, bd, sd = h[HH][0], h[CY][0], h[BD][0], h[SD][0]
            allc = np.sort(np.concatenate([hh, cy]))
            src_tag = {}
            for (t, pad, st) in cym:
                src = 1 if pad in (5, 7) else 0
                f = int(round(t * 100)); f = min(max(f, 0), len(act) - 20)
                seg = F[f:f + 3].mean(0); tail = F[f + 8:f + 20].mean(0) if f + 20 <= len(F) else seg
                e = np.exp(seg) if seg.max() > 20 else seg  # feats are log-ish; use as is for shape below
                w = seg - seg.min(); cen = (w * np.arange(84)).sum() / (w.sum() + 1e-9)
                hi = w[60:].sum() / (w.sum() + 1e-9)
                dec = (tail[48:] - tail[:20].mean()).mean() - (seg[48:] - seg[:20].mean()).mean()
                jump = F[f:f + 3, 48:].mean() - F[max(f - 5, 0):max(f - 1, 1), 48:].mean()
                same = cy if src else hh
                prevs = same[same < t - 1e-3]; prevs_any = allc[allc < t - 1e-3]; nexts = same[same > t + 1e-3]
                ioi = (t - prevs[-1]) if len(prevs) else 9.0; ion = (nexts[0] - t) if len(nexts) else 9.0
                m = np.abs(rt - t) <= 0.05
                lane = int(rp[np.argmin(np.abs(rt - t))]) if m.any() else -1
                rows.append([si, t, src, lane, pad, act[f, HH], act[f, CY], cen, hi, dec, jump,
                             np.sum(np.abs(cy - t) <= 1), np.sum(np.abs(hh - t) <= 1), np.sum(np.abs(cy - t) <= 4), np.sum(np.abs(hh - t) <= 4),
                             ioi if src else 9.0, (t - prevs_any[-1]) if len(prevs_any) else 9.0,
                             abs(np.log((ioi + 1e-3) / (ion + 1e-3))), near(bd, t, 0.03), near(sd, t, 0.03), a.env[f], 0])
            s.free()
    X = np.array(rows, np.float32)
    np.save(OUT + f"hits_{split}.npy", X)
    print(X.shape)
if __name__ == "__main__": run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
