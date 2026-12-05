"""Score the DrumSep 6-stem teacher on MDB (Demucs stems): separability analysis + relabelling of the GRPO model's hits.
Run (project env):  PYTHONPATH=... uv run python experiments/instr/drumsep_eval.py
Rule fixed a priori (NOT tuned on MDB): E_s(t) = sum of squared samples of stem s in [t-10ms, t+80ms]; a cymbal hit
(pad 3/5/7) becomes y_cym / b_cym / g_cym by argmax of E over (hh, ride, crash).  Drum hits (kick/snare/tom) use
argmax over (kick, snare, toms) stems in [t-10ms, t+60ms] for the tom-vs-snare/kick variant."""
import json, sys, os
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
import mdb
from chartgen import config
from chartgen.events import Events
from common import decode_fast, predict
from chartgen.model import load

SD = config.DATA_ROOT / "instruments" / "drumsep" / "stems"
S = {"kick": 0, "snare": 1, "toms": 2, "hh": 3, "ride": 4, "crash": 5}
PRE, POST_C, POST_D = 0.010, 0.080, 0.060


def cums(st):
    return np.concatenate([np.zeros((6, 1)), np.cumsum(st.astype(np.float64) ** 2, axis=1)], 1)


def energy(cs, t, post, sr=44100):
    """[n,6] window energies for onset times t"""
    a = np.clip(((np.asarray(t) - PRE) * sr).astype(int), 0, cs.shape[1] - 1)
    b = np.clip(((np.asarray(t) + post) * sr).astype(int), 0, cs.shape[1] - 1)
    return (cs[:, b] - cs[:, a]).T + 1e-12


def auc(pos, neg):
    x = np.concatenate([pos, neg]); r = x.argsort().argsort() + 1
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def pct(x):
    return [round(float(v), 2) for v in np.percentile(x, [10, 25, 50, 75, 90])]


if __name__ == "__main__":
    trs = mdb.tracks("sep")
    ck = str(config.DATA_ROOT / "experiments/rl_grpo_fix/v1_best.pt")
    m, c = load(ck, "cpu"); th = np.asarray(c["thresholds"], np.float32)
    base, rel, rel_tom, rel_both = {}, {}, {}, {}
    ana = {k: [] for k in ("hihat", "ride", "crash", "kick", "snare", "high_tom", "low_tom")}
    for tr in trs:
        z = np.load(SD / f"{tr.name}.npz"); cs = cums(z["stems"])
        ev = decode_fast(predict(m, tr.feats, "cpu"), th); base[tr.name] = ev
        # analysis on TRUE hits (labels)
        for lab_cls in ana:
            idx = [i for i, l in enumerate(tr.labels) if mdb.REQ.get(str(l)) == lab_cls]
            if idx:
                ana[lab_cls].append(energy(cs, tr.times[idx], POST_D if lab_cls in ("kick", "snare", "high_tom", "low_tom") else POST_C))
        # relabel cymbals
        pads = ev.pads.copy(); pads2 = ev.pads.copy()
        cm = np.isin(pads, [3, 5, 7])
        if cm.any():
            E = energy(cs, ev.times[cm], POST_C)[:, [3, 4, 5]]
            pads[cm] = np.array([3, 5, 7])[E.argmax(1)]
        rel[tr.name] = Events(ev.times, pads, ev.probs)
        # relabel drums by kick/snare/toms stems (tom pad kept if already a tom, else pad 4)
        dm = np.isin(pads2, [0, 1, 2, 4, 6])
        pt = pads.copy()
        if dm.any():
            E = energy(cs, ev.times[dm], POST_D)[:, [0, 1, 2]]
            a = E.argmax(1); old = pads2[dm]
            new = np.where(a == 0, 0, np.where(a == 1, 1, np.where(np.isin(old, [2, 4, 6]), old, 4)))
            pads2[dm] = new; pt[dm] = new
        rel_tom[tr.name] = Events(ev.times, pads2, ev.probs)
        rel_both[tr.name] = Events(ev.times, pt, ev.probs)
        print(tr.name, flush=True)
    out = {}
    for name, p in (("GRPO v1 358 alone", base), ("+ cymbal relabel (drumsep)", rel), ("+ tom/snare/kick relabel only", rel_tom), ("+ both", rel_both)):
        r = mdb.score(p, "sep"); out[name] = r; print(mdb.summary(name, r))
        print("   cym confusion:", r["cym_confusion_rows_ref_hihat_ride_crash_cols_pred_hihat_ride_crash_none"], " per class:", json.dumps(r["per_class"]))
    A = {k: np.concatenate(v) for k, v in ana.items()}
    sep = {"n_hits": {k: len(v) for k, v in A.items()}}
    # cymbal separability: argmax accuracy among hh/ride/crash stems at true cymbal hits, log-ratio distributions
    cm = np.zeros((3, 3), int)
    for i, k in enumerate(("hihat", "ride", "crash")):
        a = A[k][:, [3, 4, 5]].argmax(1)
        for j in range(3): cm[i, j] = int((a == j).sum())
    sep["cym_argmax_confusion_rows_true_hh_ride_crash_cols_stem_hh_ride_crash"] = cm.tolist()
    lr = lambda E, i, j: np.log10(E[:, i] / E[:, j])
    sep["log10(E_ride/E_crash) pct10/25/50/75/90"] = {k: pct(lr(A[k], 4, 5)) for k in ("hihat", "ride", "crash")}
    sep["log10(E_hh/max(E_ride,E_crash)) pct"] = {k: pct(np.log10(A[k][:, 3] / A[k][:, 4:6].max(1))) for k in ("hihat", "ride", "crash")}
    sep["AUC ride-vs-crash on log(E_ride/E_crash)"] = round(float(auc(lr(A["ride"], 4, 5), lr(A["crash"], 4, 5))), 3)
    sep["AUC hh-vs-(ride,crash) on log(E_hh/max(E_ride,E_crash))"] = round(float(auc(np.log10(A["hihat"][:, 3] / A["hihat"][:, 4:6].max(1)), np.log10(np.concatenate([A["ride"], A["crash"]])[:, 3] / np.concatenate([A["ride"], A["crash"]])[:, 4:6].max(1)))), 3)
    # drums
    cmd = np.zeros((4, 3), int)
    for i, k in enumerate(("kick", "snare", "high_tom", "low_tom")):
        a = A[k][:, [0, 1, 2]].argmax(1)
        for j in range(3): cmd[i, j] = int((a == j).sum())
    sep["drum_argmax_confusion_rows_true_kick_snare_hightom_lowtom_cols_stem_kick_snare_toms"] = cmd.tolist()
    sep["log10(E_toms/max(E_kick,E_snare)) pct"] = {k: pct(np.log10(A[k][:, 2] / A[k][:, :2].max(1))) for k in ("kick", "snare", "high_tom", "low_tom")}
    out["separability"] = sep; print(json.dumps(sep, indent=1))
    zs = [np.load(p) for p in sorted(SD.glob("*.npz"))]
    out["runtime_s_per_min_audio_cpu"] = round(sum(float(z["sec"]) for z in zs) / (sum(float(z["dur"]) for z in zs) / 60), 1)
    (config.DATA_ROOT / "instruments/drumsep/drumsep_eval.json").write_text(json.dumps(out, indent=1))
