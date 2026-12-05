"""How much does post() (resolve_conflicts) cost cymbals? Compare tp/n_est per class with resolve=True vs False."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]) + "/experiments/heur_opt")
import kit, base
split = sys.argv[1] if len(sys.argv) > 1 else "tune_small"
S = kit.songs(split)
def pred(resolve):
    def p(song):
        hits = base.detect(song); ev = base.kick_snare(song, hits) + base.toms(song, hits) + base.cymbals(song, hits)
        t, pad, pr = zip(*ev); return kit.finish(t, pad, song.act, probs=pr, resolve=resolve)
    return p
for rs in (True, False):
    r = kit.evaluate(pred(rs), S); pc = r["per_class"]
    print("resolve", rs, "f1", r["f1"], {k: (v["tp"], v["n_est"], v["f1"]) for k, v in pc.items()}, r["violations_per_100"])
