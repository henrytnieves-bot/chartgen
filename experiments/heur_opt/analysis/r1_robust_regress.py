import json, sys, numpy as np
sys.path.insert(0, "experiments/heur_opt")
import kit
S = "/Volumes/maxone/chartgen/experiments/heur_opt/scratch/r1_robust/"
c, b, m = (json.load(open(S + f"ho_{x}.json")) for x in ("cand", "base", "merged"))
for k in c["per_class"]:
    print(k, "cand %.3f base %.3f d %+.3f  n_est %d/%d n_ref %d" % (c["per_class"][k]["f1"], b["per_class"][k]["f1"], c["per_class"][k]["f1"]-b["per_class"][k]["f1"], c["per_class"][k]["n_est"], b["per_class"][k]["n_est"], c["per_class"][k]["n_ref"]))
print("viol", c["violations_per_100"])
sl = {s.md5: s for s in kit.songs("holdout")}
for nm, o in (("base", b), ("merged", m)):
    d = {k: c["per_song_f1"][k] - o["per_song_f1"][k] for k in c["per_song_f1"]}
    v = np.array(list(d.values()))
    print(nm, "worse>0.03:", int((v < -0.03).sum()), "better>0.03:", int((v > 0.03).sum()), "worse>0.1:", int((v < -0.1).sum()), "of", len(v), "mean d %.4f" % v.mean())
    if nm == "base":
        worst = sorted(d, key=d.get)[:12]
        for k in worst:
            s = sl[k]; r = s.ref
            pads = np.bincount(r.pads, minlength=8)
            print(k[:8], "d %+.3f cand %.3f base %.3f len %.0fs nref %d refpads %s %s" % (d[k], c["per_song_f1"][k], o["per_song_f1"][k], s.seconds, len(r), pads.tolist(), (s.artist or "")[:20]))
        # features of the worse set
        W = [k for k in d if d[k] < -0.03]
        def prof(keys):
            P = np.array([np.bincount(sl[k].ref.pads, minlength=8) / max(1, len(sl[k].ref)) for k in keys]).mean(0)
            return np.round(P, 3).tolist(), np.mean([sl[k].seconds for k in keys]), np.mean([len(sl[k].ref)/sl[k].seconds for k in keys])
        print("worse set profile (pad share, mean secs, notes/s):", prof(W))
        print("all profile:", prof(list(d)))
