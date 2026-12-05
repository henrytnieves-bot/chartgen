"""Print headline numbers of results/<key>_<split>[ _limitN].json files:  .venv/bin/python experiments/kitsep/summ.py <file> ..."""
import json, sys
for p in sys.argv[1:]:
    a = json.load(open(p)); f = lambda x, n=2: "n/a" if x is None else f"{x:.{n}f}"
    print(f"== {a['cand']} / {a['split']} / {a['n_items']} items / {a['minutes']:.1f} min  ({a['name']})")
    print(f"rejection dB (unmasked, time-domain) mean {f(a['rej_unmasked_db_mean_over_instrument_entries'])} median {f(a['rej_unmasked_db_median'])} | spectral {f(a['spec_rej_unmasked_db_mean'])} | all onsets {f(a['rej_all_db_mean_over_instrument_entries'])} | noise-floor-limited max {f(a['floor_db_mean'])}")
    for g in ("group", "instrument", "style", "level"):
        print(f"  by {g}: " + "  ".join(f"{k} {f(v['mean'],1)}/{f(v['spec_mean'],1)}(n{v['n']})" for k, v in a[f'rej_unmasked_db_by_{g}'].items()))
    print(f"SI-SDR vs drum-only ref: input mix {f(a['sisdr_input_mix_mean'])} | S(M) {f(a['sisdr_clean_mean'])} | S(M+P) {f(a['sisdr_perc_mean'])} | delta {f(a['sisdr_delta_perc_minus_clean'])}; logmel dist {f(a['logmel_clean_mean'])} -> {f(a['logmel_perc_mean'])}")
    print(f"chart F1 clean mix: " + " ".join(f"{k} {v['f1']:.3f}" for k, v in a['f1_clean'].items()) + f" mean {f(a['f1_clean_mean_of_datasets'],3)} | with perc: " + " ".join(f"{k} {v['f1']:.3f}" for k, v in a['f1_perc'].items()) + f" mean {f(a['f1_perc_mean_of_datasets'],3)}")
    print(f"false perc notes/min: with perc {f(a['fp_perc_per_min'])} clean-mix {f(a['fp_clean_per_min'])} net {f(a['fp_net_per_min'])} | extra notes/min {f(a['extra_notes_per_min'])}; by instr " + str({k: round(v, 1) for k, v in a['fp_net_per_min_by_instrument'].items()}) + f"; by pad {a['fp_net_by_pad_total_kick_snare_yT_yC_bT_bC_gT_gC']}")
    print(f"runtime {f(a['runtime_sec_per_audio_min'])} s per audio-min (2 separations/item), peak RSS {f(a['peak_rss_mb'],0)} MB")
    if "delta_f1_clean_vs_baseline" in a: print("dF1 vs baseline clean", a["delta_f1_clean_vs_baseline"], "perc", a["delta_f1_perc_vs_baseline"])
