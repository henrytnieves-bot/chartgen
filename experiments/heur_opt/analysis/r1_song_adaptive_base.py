"""Per-song v1 stats + audio statistics on a split -> pickle in scratch. usage: ... <split>"""
import sys, os, pickle, time
import numpy as np
sys.path.insert(0, "experiments/heur_opt")
import kit, base
from chartgen.events import class_counts, Events
SC = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_diag_song_adaptive/"

def win_cc(est, ref, a, b):
    def cut(e):
        m = (e.times >= a) & (e.times < b)
        return Events(e.times[m], e.pads[m])
    return class_counts(cut(est), cut(ref))

def main(split):
    rows = []
    t0 = time.time()
    with kit.cpu_slots(1):
        for i, s in enumerate(kit.songs(split)):
            v = s.blind()
            est = base.predict(v); ref = s.ref
            act, env = v.act, v.env
            st = kit.song_stats(est, ref)
            T = v.seconds
            hits = base.detect(v)
            a4 = v.audio4k
            r = dict(md5=s.md5, T=T, cc=st["cc"], lc=st["lc"], oc=st["oc"], conf=st["conf"], n_est=len(est), n_ref=len(ref),
                     act_mean=act.mean(0), act_p95=np.percentile(act, 95, axis=0), act_max=act.max(0),
                     npk=np.array([len(hits[k][0]) for k in range(5)]), env_mean=float(env.mean()), env_p90=float(np.percentile(env, 90)),
                     rms=float(np.sqrt(np.mean(a4[::4] ** 2))), quiet=float(np.mean(env < 0.02)),
                     intro=win_cc(est, ref, 0, 15), outro=win_cc(est, ref, T - 15, T + 1), mid=win_cc(est, ref, 15, T - 15),
                     ref_first=float(ref.times.min()) if len(ref) else -1, ref_last=float(ref.times.max()) if len(ref) else -1,
                     est_first=float(est.times.min()) if len(est) else -1, est_last=float(est.times.max()) if len(est) else -1,
                     kick2x=int(len(s.chart.get("kick2x", [])) if s.chart.get("kick2x") is not None else 0),
                     charter=s.charter)
            rows.append(r); s.free()
    pickle.dump(rows, open(SC + f"base_{split}.pkl", "wb"))
    print(split, len(rows), time.time() - t0)
main(sys.argv[1])
