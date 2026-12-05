"""Cymbal oracles on base.py. usage: r1_cymbals_oracle.py <split> [n]"""
import sys, os, json, pickle
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
from kit import Pad, HH, CY
CYM = [3, 5, 7]

def match_lane(t, ref_t, ref_p, tol=0.05):
    """lane of nearest ref cymbal within tol, else -1"""
    if not len(ref_t): return np.full(len(t), -1)
    i = np.clip(np.searchsorted(ref_t, t), 1, len(ref_t) - 1)
    j = np.where(np.abs(ref_t[i - 1] - t) <= np.abs(ref_t[i] - t), i - 1, i)
    return np.where(np.abs(ref_t[j] - t) <= tol, ref_p[j], -1)

def run(split, n=None):
    songs = kit.songs(split, n)
    names = ["base", "lane_oracle", "prec_only", "lane+prec", "recall_only", "perfect_cym", "ycym_lane_only", "bcym_gcym_only"]
    stats = {k: [] for k in names}
    det = np.zeros((3, 5), np.int64)  # ref lane x [HH only, CY only, both, none, total] at base thresholds
    detlow = np.zeros((3, 4), np.int64)
    with kit.cpu_slots(1):
        for s in songs:
            a = s.blind(); ref = s.ref
            hits = base.detect(a)
            other = base.kick_snare(a, hits) + base.toms(a, hits)
            cym = base.cymbals(a, hits)
            ct = np.array([e[0] for e in cym]); cp = np.array([e[1] for e in cym]); cs = np.array([e[2] for e in cym])
            m = np.isin(ref.pads, CYM); rt, rp = ref.times[m], ref.pads[m]
            o = np.argsort(rt); rt, rp = rt[o], rp[o]
            ml = match_lane(ct, rt, rp) if len(ct) else np.zeros(0, int)
            def mk(pads, keep=None, extra=()):
                ev = other + [(ct[i], int(pads[i]), cs[i]) for i in range(len(ct)) if keep is None or keep[i]] + list(extra)
                return base.post(a, ev)
            lane_or = np.where(ml >= 0, ml, cp)
            # missing ref cymbal notes (no detected hit within 50ms)
            if len(ct):
                st = np.sort(ct); k = np.clip(np.searchsorted(st, rt), 1, len(st) - 1) if len(st) > 1 else None
            if len(ct) > 1:
                d = np.minimum(np.abs(st[k - 1] - rt), np.abs(st[k] - rt)); miss = d > 0.05
            else:
                miss = np.ones(len(rt), bool)
            extra = [(rt[i], int(rp[i]), 0.5) for i in np.nonzero(miss)[0]]
            res = {
                "base": mk(cp),
                "lane_oracle": mk(lane_or),
                "prec_only": mk(cp, ml >= 0),
                "lane+prec": mk(lane_or, ml >= 0),
                "recall_only": mk(cp, None, extra),
                "perfect_cym": mk(lane_or, ml >= 0, extra),
                # lane oracle restricted: only fix y vs (b/g) boundary, or only b vs g
                "ycym_lane_only": mk(np.where((ml >= 0) & ((ml == 3) | (cp == 3)), np.where(ml >= 0, ml, cp), cp)),
                "bcym_gcym_only": mk(np.where((ml == 5) | (ml == 7), ml, cp)),
            }
            for k_, ev in res.items(): stats[k_].append(kit.song_stats(ev, ref))
            # detection table at base and low thresholds
            for tag, ths in (("base", base.P["th"]), ("low", [0.22, 0.24, 0.32, 0.10, 0.10])):
                P2 = dict(base.P); P2["th"] = ths
                h2 = base.detect(a, P2)
                for lane_i, lane in enumerate(CYM):
                    for t in rt[rp == lane]:
                        hh = len(h2[HH][0]) and np.min(np.abs(h2[HH][0] - t)) <= 0.05
                        cy = len(h2[CY][0]) and np.min(np.abs(h2[CY][0] - t)) <= 0.05
                        if tag == "base": det[lane_i, 0 if hh and not cy else 1 if cy and not hh else 2 if hh and cy else 3] += 1; det[lane_i, 4] += 1
                        else: detlow[lane_i, 0 if hh and not cy else 1 if cy and not hh else 2 if hh and cy else 3] += 1
            s.free()
    out = {k: kit.aggregate(v) for k, v in stats.items()}
    for k, v in out.items():
        pc = v["per_class"]
        print(f"{k:16s} f1 {v['f1']:.4f} one_tom {v['one_tom_f1']:.4f} lane {v['lane_f1']:.4f} | " + " ".join(f"{c} {pc[c]['f1']:.3f}" for c in ("y_cym", "b_cym", "g_cym")))
    print("detection (rows y,b,g ref lane; cols HHonly CYonly both none total) base thresholds\n", det)
    print("low thresholds hh/cy=0.10 (HHonly CYonly both none)\n", detlow)
    json.dump({"res": out, "det": det.tolist(), "detlow": detlow.tolist()}, open(f"/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_cymbals/oracle_{split}.json", "w"))
    return out
if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
