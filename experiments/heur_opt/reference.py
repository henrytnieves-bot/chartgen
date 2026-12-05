"""v1 reference numbers on every split (run once after prep; printed text goes into the agents' prompts)."""
import json
import os
import sys
import time

os.environ["HEUR_ALLOW_VAL"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kit

if __name__ == "__main__":
    out, lines = {}, []
    for sp in ("tune_small", "tune", "holdout_small", "holdout", "val"):
        t = time.time()
        r = kit.evaluate_file(None, split=sp, workers=3)
        dt = time.time() - t
        out[sp] = {k: r[k] for k in ("f1", "one_tom_f1", "lane_f1", "n_songs", "per_class", "violations_per_100")}
        out[sp]["seconds"] = round(dt, 1)
        pc = "  ".join(f"{k} {v['f1']:.3f}" for k, v in r["per_class"].items())
        if sp != "val":
            lines.append(f"- {sp} ({r['n_songs']} songs): f1 {r['f1']:.4f}, one_tom_f1 {r['one_tom_f1']:.4f}, lane_f1 {r['lane_f1']:.4f} | {pc}")
        print(f"{sp}: n={r['n_songs']} f1 {r['f1']:.4f} one_tom {r['one_tom_f1']:.4f} lane {r['lane_f1']:.4f} ({dt:.0f}s)\n   {pc}", flush=True)
    out["text"] = "\n".join(lines)
    (kit.OUT / "reference.json").write_text(json.dumps(out, indent=1))
    print(out["text"])
