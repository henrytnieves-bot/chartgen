"""Print markdown tables from res_*.json. Usage: uv run python experiments/instr/relabel_report.py"""
import json, sys
from pathlib import Path
R = Path("/Volumes/maxone/chartgen/instruments/relabel")
V = [v for v in ("start", "control", "A", "B", "C") if (R / f"res_{v}.json").exists()]
res = {v: json.load(open(R / f"res_{v}.json")) for v in V}
print("| variant | MDB F1 | kick | snare | hihat | ride | crash | hi tom | low tom | ride P/R | crash P/R | colour acc | cym confusion (hh;ride;crash -> hh/ride/crash/none) |")
print("|" + "---|" * 13)
for v in V:
    m = res[v]["mdb_sep"]; pc = m["per_class"]
    pr = lambda c: "/".join(f"{pc[c][k]:.2f}" for k in ("p", "r")) if "p" in pc[c] else str(pc[c])
    cm = m["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"]
    print(f"| {v} | {m['f1']:.3f} | " + " | ".join(f"{pc[c]['f1']:.2f}" for c in ("kick","snare","hihat","ride","crash","high_tom","low_tom"))
          + f" | {pr('ride')} | {pr('crash')} | {m['ride_crash_colour_acc']} | {cm} |")
print()
print("| variant | val F1 vs ORIGINAL (thr tuned on orig train40) | vs original (thr tuned on own labels) | val F1 vs relabelled(own rule) | control/start vs A / B / C labels |")
print("|---|---|---|---|---|")
for v in V:
    r = res[v]
    rl = r.get("val_vs_relabelled", {}).get("f1")
    others = " / ".join(f"{r[f'val_vs_relabelled_{k}']['f1']:.4f}" for k in "ABC") if "val_vs_relabelled_A" in r else ""
    print(f"| {v} | {r['val_vs_original']['f1']:.4f} | {r['val_vs_original_thr_trained_labels']['f1']:.4f} | {'' if rl is None else f'{rl:.4f}'} | {others} |")
for v in V:
    print(v, "val per-class vs original", res[v]["val_vs_original"]["per_class"])
