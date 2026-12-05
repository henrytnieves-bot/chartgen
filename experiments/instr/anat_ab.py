"""Questions A (hi-hat on blue), B (crash on blue), F (blue precision) on ENST sep and MDB sep. CPU only.
Usage: uv run python experiments/instr/anat_ab.py   -> anat/ab_<bench>.json + ab_report.txt"""
import sys, json, collections
sys.path.insert(0, "experiments/instr")
from anat_lib import *

COLS = ["on_yellow(hihat)", "on_blue(ride)", "on_green(crash)", "none"]
KS = {"enst": {"bd", "sd", "sd-", "rs", "cs"}, "mdb": {"KD", "SD", "SDB", "SDF", "SDD", "SDNS", "SST"}}
RIDE = {"enst": {"rc2", "rc3", "rc4"}, "mdb": {"RDC", "RDB"}}
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); lines.append(s); print(s, flush=True)

def tab(counter, keys=COLS):
    return {k: v for k, v in counter.items()}

R = {}
for kind in ("enst", "mdb"):
    trs = light_tracks(kind)
    H = hits(kind, trs)
    for V in VARS:
        probs = load_probs(V); th = thr(V)
        evs = {}; Ps = {}
        for tr in trs:
            Pm = probs[f"{kind}/{tr['name']}"]; Ps[tr["name"]] = Pm; evs[tr["name"]] = dec(Pm, th)
        cc = {tr["name"]: cym_events(evs[tr["name"]]) for tr in trs}
        M = cym_conf_events(kind, trs, evs)
        P(f"\n######## {kind} sep  model={V}  cymbal confusion (rows hihat/ride/crash; cols yellow/blue/green/none) = {M.tolist()}")
        if kind == "enst" and V == "inst_all": assert M.tolist() == [[6506, 1226, 67, 1419], [20, 1399, 16, 274], [72, 371, 146, 115]], M.tolist()
        has_ride = {tr["name"]: bool(np.isin(tr["labels"], list(RIDE[kind])).any()) for tr in trs}
        crash_times = {tr["name"]: np.array(sorted(t for t, l in zip(tr["times"], tr["labels"]) if cls_of(kind, l) == "crash")) for tr in trs}
        ks_times = {tr["name"]: np.array(sorted(t for t, l in zip(tr["times"], tr["labels"]) if l in KS[kind])) for tr in trs}
        rows = []  # per hit record
        for (i, t, l, c) in H:
            tr = trs[i]; ct, cp = cc[tr["name"]]
            col = match_col(ct, cp, t); pr = frame_probs(Ps[tr["name"]], t)
            ctm = crash_times[tr["name"]]
            prior = bool(((ctm < t - 1e-6) & (ctm >= t - 2.0)).any())
            kt = ks_times[tr["name"]]
            ks = bool(len(kt) and np.abs(kt - t).min() <= 0.03)
            rows.append(dict(track=tr["name"], drummer=tr["drummer"], real=tr["real"], t=t, label=l, cls=c, col=col, py=float(pr[0]), pb=float(pr[1]), pg=float(pr[2]),
                             has_ride=has_ride[tr["name"]], prior_crash=prior, kick_snare=ks))
        # ---------- A
        hh = [r for r in rows if r["cls"] == "hihat"]
        def split(rs, key):
            d = collections.defaultdict(lambda: np.zeros(4, int))
            for r in rs: d[key(r)][r["col"]] += 1
            return {str(k): v.tolist() + [int(v.sum())] for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))}
        A_ = {"by_label": split(hh, lambda r: r["label"]), "by_drummer": split(hh, lambda r: (r["drummer"], r["label"])),
              "by_has_ride": split(hh, lambda r: (r["has_ride"], r["label"])), "by_real": split(hh, lambda r: (r["real"], r["label"]))}
        trk = split(hh, lambda r: r["track"])
        A_["top_tracks_by_hihat_on_blue"] = sorted(((k, v) for k, v in trk.items()), key=lambda kv: -kv[1][1])[:10]
        P("A. hi-hat hits by predicted column [yellow, blue, green, none, total]")
        for k in ("by_label", "by_drummer", "by_has_ride", "by_real"):
            P(" ", k); [P("    ", a, b) for a, b in A_[k].items()]
        P("  top tracks hi-hat->blue:"); [P("    ", a, b, "has_ride", has_ride[a]) for a, b in A_["top_tracks_by_hihat_on_blue"]]
        # ---------- B
        cr = [r for r in rows if r["cls"] == "crash"]
        thb, thg = th[5], th[7]
        B_ = {"by_label": split(cr, lambda r: r["label"]), "by_drummer": split(cr, lambda r: r["drummer"]), "by_has_ride": split(cr, lambda r: r["has_ride"]),
              "by_prior_crash_2s": split(cr, lambda r: r["prior_crash"]), "by_kick_snare_coincide": split(cr, lambda r: r["kick_snare"]),
              "by_track": split(cr, lambda r: r["track"])}
        bins = [0, .2, .4, .6, .8, 1.0001]
        hist = {}
        for name, cols in (("crash_on_blue", [1]), ("crash_on_green", [2]), ("crash_none", [3]), ("crash_on_yellow", [0])):
            H2 = np.zeros((5, 5), int)
            for r in cr:
                if r["col"] in cols:
                    H2[np.digitize(r["pb"], bins) - 1, np.digitize(r["pg"], bins) - 1] += 1
            hist[name] = H2.tolist()
        B_["hist_rows_pb_cols_pg_bins_0_.2_.4_.6_.8_1"] = hist
        cb = [r for r in cr if r["col"] == 1]
        fired = collections.Counter()
        for r in cb:
            fb, fg = r["pb"] >= thb, r["pg"] >= thg
            fired["both_fired(pb>=thb & pg>=thg)" if fb and fg else "only_b_fired" if fb else "only_g_fired" if fg else "neither_above_thr(candidate below thr)"] += 1
        B_["crash_on_blue_firing_state"] = dict(fired)
        B_["crash_on_blue_pg_bins"] = {"pg<0.1": sum(r["pg"] < .1 for r in cb), "0.1-0.3": sum(.1 <= r["pg"] < .3 for r in cb), f"0.3-thg": sum(.3 <= r["pg"] < thg for r in cb), ">=thg": sum(r["pg"] >= thg for r in cb)}
        B_["crash_on_blue_median_pb_pg"] = [float(np.median([r["pb"] for r in cb])), float(np.median([r["pg"] for r in cb]))] if cb else None
        B_["crash_on_green_median_pb_pg"] = [float(np.median([r["pb"] for r in cr if r["col"] == 2])), float(np.median([r["pg"] for r in cr if r["col"] == 2]))] if any(r["col"] == 2 for r in cr) else None
        P(f"B. crashes ({len(cr)}), thresholds b={thb:.2f} g={thg:.2f}; cols [yellow, blue, green, none, total]")
        for k in ("by_label", "by_drummer", "by_has_ride", "by_prior_crash_2s", "by_kick_snare_coincide"):
            P(" ", k); [P("    ", a, b) for a, b in B_[k].items()]
        P("  crash-on-blue firing state", B_["crash_on_blue_firing_state"], "pg bins", B_["crash_on_blue_pg_bins"], "median(pb,pg)", B_["crash_on_blue_median_pb_pg"])
        P("  crash-on-green median(pb,pg)", B_["crash_on_green_median_pb_pg"])
        for k, v in hist.items(): P("  hist", k, "rows pb bins, cols pg bins:", v)
        # ---------- F
        F_ = collections.Counter(); Fr = collections.Counter()
        for tr in trs:
            ev = evs[tr["name"]]; et = np.asarray(ev.times, float)[np.asarray(ev.pads) == 5]
            tt, ll = tr["times"], tr["labels"]
            for t in et:
                near = np.abs(tt - t) <= TOL
                cyc = [(abs(tt[j] - t), ll[j]) for j in np.nonzero(near)[0] if cls_of(kind, ll[j]) or ll[j] in ("c4", "c4#ride")]
                if cyc: lab = min(cyc)[1]
                else:
                    oth = [(abs(tt[j] - t), ll[j]) for j in np.nonzero(near)[0]]
                    lab = ("other:" + min(oth)[1]) if oth else "nothing"
                key = lab if lab in ("nothing",) or lab.startswith("other:") else (cls_of(kind, lab) + ":" + lab if cls_of(kind, lab) else lab)
                F_[key] += 1; Fr[("real" if tr["real"] else "midi", cls_of(kind, lab) or ("other" if lab != "nothing" else "nothing"))] += 1
        P(f"F. everything on blue ({sum(F_.values())} events) by true instrument:", dict(sorted(F_.items(), key=lambda kv: -kv[1])))
        P("   by real/midi x class:", {str(k): v for k, v in sorted(Fr.items())})
        R[f"{kind}/{V}"] = dict(conf=M.tolist(), A=A_, B=B_, F=dict(F_), rows_n=len(rows))
        json.dump(rows, open(A / f"hitrows_{kind}_{V}.json", "w"))
json.dump(R, open(A / "ab_results.json", "w"), indent=1, default=str)
open(A / "ab_report.txt", "w").write("\n".join(lines))
