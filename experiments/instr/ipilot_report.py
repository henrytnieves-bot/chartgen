"""Tables + paired bootstrap (1,000 resamples over tracks) vs control from eval_*.json. Usage: ipilot_report.py v1 v2 ..."""
import json, sys
import numpy as np
from pathlib import Path
OUT = Path("/Volumes/maxone/chartgen/instruments/ipilot")
vs = sys.argv[1:]; R = {v: json.load(open(OUT / f"eval_{v}.json")) for v in vs}
KEY = "cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"
ENT = {"crash_as_crash": (2, 2), "crash_on_blue": (2, 1), "hihat_on_blue": (0, 1), "ride_as_ride": (1, 1)}
rng = np.random.default_rng(0)
def trackmat(r, key, names=None):
    d = r[key]; names = names or sorted(d); return names, np.array([d[n] for n in names], np.int64)
sets = [("MDB sep", "mdb_sep_tracks", None), ("MDB clean", "mdb_clean_tracks", None), ("ENST sep all", "enst_sep_tracks", None),
        ("ENST sep real-backing", "enst_sep_tracks", "real")]
for v in vs:
    r = R[v]; print(f"\n######## {v}")
    for nm, k in (("MDB sep", "mdb_sep"), ("MDB clean", "mdb_clean"), ("ENST sep", "enst_sep"), ("ENST sep real", "enst_sep_real"), ("ENST sep midi", "enst_sep_midi")):
        x = r[k]; print(f"{nm}: F1 {x['f1']:.4f}  " + "  ".join(f"{c} P{d['p']:.2f}/R{d['r']:.2f}/F{d['f1']:.2f}(n{d['n_ref']})" for c, d in x["per_class"].items()))
        print("   cym confusion", x[KEY])
    d = r["instdev_sep"]; print("inst dev sep: F1", d["f1"], d["per_class_f1"]); print("   cym", d["cym_confusion"]); print("   by fine", d["cym_by_fine_cols_hihat_ride_crash_none"])
    print("chart val", {k: r["chart_val"][k] for k in ("a_strict8", "b_tom_merged", "c_tom_and_cym_merged")})
if "control" in R:
    print("\n==== counts and paired bootstrap difference vs control (95% interval of variant minus control, summed over resampled tracks)")
    for nm, key, sub in sets:
        names = sorted(R["control"][key]); 
        if sub == "real": names = [n for n in names if n in set(R["control"]["enst_real_names"])]
        base = trackmat(R["control"], key, names)[1]; idx = rng.integers(0, len(names), (1000, len(names)))
        print(f"-- {nm} ({len(names)} tracks)")
        for v in vs:
            M = trackmat(R[v], key, names)[1]; out = []
            for e, (i, j) in ENT.items():
                tot = int(M[:, i, j].sum()); d = (M[:, i, j] - base[:, i, j])[idx].sum(1); lo, hi = np.percentile(d, [2.5, 97.5])
                out.append(f"{e} {tot} (diff {int(M[:, i, j].sum() - base[:, i, j].sum()):+d} [{lo:+.0f},{hi:+.0f}])")
            print(f"  {v:12s} " + " | ".join(out))
