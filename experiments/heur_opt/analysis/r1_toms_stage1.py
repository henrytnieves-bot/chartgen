"""Stage 1: per-song cache of TT hits (+matched ref lane, pitch estimators) and oracle-variant evaluation on a split.
usage: uv run python experiments/heur_opt/analysis/r1_toms_stage1.py tune_small [n]"""
import os, sys, pickle, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import kit, base
from kit import Pad, TT, TOMS, Events
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_toms/"
SR = 4000

def match(est_t, ref_t, tol=0.05):
    """greedy one-to-one on sorted lists -> for each est idx the ref idx or -1"""
    m = -np.ones(len(est_t), int); j = 0; used = set()
    for i, t in enumerate(est_t):
        while j < len(ref_t) and ref_t[j] < t - tol: j += 1
        k = j
        while k < len(ref_t) and ref_t[k] <= t + tol:
            if k not in used: m[i] = k; used.add(k); break
            k += 1
    return m

def pitches(song, t):
    a4 = song.audio4k; F = song.feats
    out = {k: [] for k in ["v1", "w150", "cent", "skip", "acf", "fb_arg", "fb_cent", "bright"]}
    for x in t:
        a = int(x * SR)
        def spec(seg, n=8192, lo=60, hi=600):
            if len(seg) < 40: return None, None
            s = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), n=n)); f = np.fft.rfftfreq(n, 1 / SR)
            b = (f >= lo) & (f <= hi); return f[b], s[b]
        f, s = spec(a4[a:a + 320]); out["v1"].append(f[np.argmax(s)] if f is not None else 0)
        f, s = spec(a4[a:a + 600], lo=50, hi=500); out["w150"].append(f[np.argmax(s)] if f is not None else 0)
        f, s = spec(a4[a:a + 320], lo=60, hi=500); out["cent"].append((f * s ** 2).sum() / (s ** 2).sum() if f is not None else 0)
        f, s = spec(a4[a + 40:a + 400]); out["skip"].append(f[np.argmax(s)] if f is not None else 0)
        seg = a4[a + 20:a + 480]
        if len(seg) > 300:
            seg = seg - seg.mean(); ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
            lo_, hi_ = SR // 400, SR // 60; l = lo_ + np.argmax(ac[lo_:hi_]); out["acf"].append(SR / l)
        else: out["acf"].append(0)
        fr = int(round(x * 100)); post = F[fr + 2:fr + 9, 19:61]; pre = F[max(0, fr - 4):fr, 19:61]
        if len(post) and len(pre):
            d = post.mean(0) - pre.mean(0); out["fb_arg"].append(int(np.argmax(d)))
            w = np.maximum(d - d.min(), 0) ** 2; out["fb_cent"].append(float((w * np.arange(42)).sum() / (w.sum() + 1e-9)))
        else: out["fb_arg"].append(0); out["fb_cent"].append(0)
        if len(post):
            m = post.mean(0); out["bright"].append(float(m[:20].mean() - m[20:].mean()))   # low(60-190Hz)-minus-mid(190-600Hz)
        else: out["bright"].append(0)
    return {k: np.array(v, float) for k, v in out.items()}

def sc(pred_ev, ref):
    return kit.song_stats(pred_ev, ref)

def main(split, n=None):
    songs = kit.songs(split, n); recs = []; agg = {}
    t0 = time.time()
    with kit.cpu_slots(1):
        for si, s in enumerate(songs):
            v = s.blind(); ref = s.ref
            hits = base.detect(v)
            tt, ts = hits[TT]
            rt, rp = ref.times, ref.pads
            tom_m = np.isin(rp, TOMS)
            m = match(tt, rt[tom_m]); rtom_idx = np.nonzero(tom_m)[0]
            lane = np.where(m >= 0, rp[tom_m][np.maximum(m, 0)], -1) if tom_m.sum() else -np.ones(len(tt), int)
            # for unmatched TT hit: what ref note is within 50ms (any class)
            near = -np.ones(len(tt), int)
            for i, t in enumerate(tt):
                if lane[i] >= 0: continue
                j = np.nonzero(np.abs(rt - t) <= 0.05)[0]
                if len(j): near[i] = rp[j[0]]
            pit = pitches(v, tt)
            # ref toms detected-or-not
            matched_ref = set(m[m >= 0].tolist())
            # nearest TT-hit-free: other ADTOF classes near missed ref toms
            miss_t = np.array([rt[tom_m][k] for k in range(tom_m.sum()) if k not in matched_ref])
            miss_pads = np.array([rp[tom_m][k] for k in range(tom_m.sum()) if k not in matched_ref], int)
            miss_peak = np.array([v.act[min(int(round(x * 100)), s.n_frames - 1), TT] for x in miss_t]) if len(miss_t) else np.zeros(0)
            rec = dict(key=v.key, tt=tt, ts=ts, lane=lane, near=near, pit=pit, miss_t=miss_t, miss_pads=miss_pads, miss_peak=miss_peak,
                       ref_pads=rp[tom_m], ref_t=rt[tom_m], dur=s.seconds)
            recs.append(rec)
            # ---- variants
            ks = base.kick_snare(v, hits); cy = base.cymbals(v, hits); tomv1 = base.toms(v, hits)
            def run(tl):
                ev = base.post(v, ks + tl + cy)
                return sc(ev, ref)
            V = {}
            V["base"] = run(tomv1)
            orc = [(t, int(lane[i]) if lane[i] >= 0 else tomv1[i][1], tomv1[i][2]) for i, t in enumerate(tt)]
            V["oracle_lane_matched"] = run(orc)
            V["oracle_lane_matched_drop_fp"] = run([o for i, o in enumerate(orc) if lane[i] >= 0])
            V["drop_all_tt_unmatched_v1lane"] = run([x for i, x in enumerate(tomv1) if lane[i] >= 0])
            # perfect tom detection, v1 pitch lane (pitch tercile at ref times)
            if tom_m.sum():
                pp = pitches(v, rt[tom_m])["v1"]
                if len(pp) >= 6 and np.ptp(pp) > 15: lo, hi = np.quantile(pp, [1 / 3, 2 / 3])
                else: lo = hi = np.median(pp)
                pad = np.where(pp > hi, 2, np.where(pp < lo, 6, 4))
                V["perfect_det_v1lane"] = run([(t, int(p), 1.0) for t, p in zip(rt[tom_m], pad)])
                V["perfect_det_perfect_lane"] = run([(t, int(p), 1.0) for t, p in zip(rt[tom_m], rp[tom_m])])
                V["perfect_det_all_blue"] = run([(t, 4, 1.0) for t in rt[tom_m]])
            else:
                for k in ["perfect_det_v1lane", "perfect_det_perfect_lane", "perfect_det_all_blue"]: V[k] = V["base"]
            # all-blue v1 detect
            V["all_blue"] = run([(t, 4, p) for t, _, p in tomv1])
            # no toms at all
            V["no_toms"] = run([])
            for k, st in V.items(): agg.setdefault(k, []).append(st)
            s.free()
            if si % 50 == 0: print(si, len(songs), f"{time.time() - t0:.0f}s", flush=True)
    pickle.dump(recs, open(SC + f"stage1_{split}.pkl", "wb"))
    print("variant              f1  one_tom  lane")
    for k, L in agg.items():
        r = kit.aggregate(L); print(f"{k:32s} {r['f1']:.4f} {r['one_tom_f1']:.4f} {r['lane_f1']:.4f}  tom f1s", [r['per_class'][c]['f1'] for c in ['y_tom', 'b_tom', 'g_tom']])
    pickle.dump({k: kit.aggregate(L) for k, L in agg.items()}, open(SC + f"variants_{split}.pkl", "wb"))

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
