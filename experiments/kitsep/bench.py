"""Kit-only separation benchmark.  A candidate is a module experiments/kitsep/cand_<key>.py exposing

    NAME: str
    separate_kit(wav: np.ndarray[C, N] float32 @ 44100 Hz, device: str) -> np.ndarray[C, N] float32   (the kit-only stem)
  optional:  USES_GPU = True (default; bench holds a gpu_slot around the call)   ORACLE = True (bench passes ref=<drum-only reference>)

    .venv/bin/python experiments/kitsep/bench.py --cand <key> --split dev|test [--limit N] [--device mps|cpu]
writes /Volumes/maxone/chartgen/kitsep/results/<key>_<split>.json (per-item json cached in results/items/<key>/<split>/, stems in stems/<key>/<split>/;
resumable, one item at a time).  Items are built by build_bench.py (see README.md for the metric definitions).
"""
import argparse
import importlib
import json
import os
import resource
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2")
os.environ.setdefault("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache_big")
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")

import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from chartgen import audio, config, model as cmodel  # noqa: E402
from chartgen.events import Events  # noqa: E402

SR = 44100
ROOT = config.DATA_ROOT / "kitsep"
CKPT = config.DATA_ROOT / "instruments" / "ifull" / "full_s0_infer.pt"
WIN = (-0.02, 0.25)      # percussion window around each injected onset (s)
KIT_MASK = (-0.03, 0.10)  # an injected onset is "masked" if a kit onset falls in [t-0.03, t+0.10]
TOL = 0.05
CAP = 100.0


def db(num: float, den: float) -> float:
    return float(np.clip(10 * np.log10((num + 1e-20) / (den + 1e-20)), -20, CAP))


def win_mask(onsets, n: int, w=WIN) -> np.ndarray:
    m = np.zeros(n, bool)
    for t in onsets:
        m[max(0, int((t + w[0]) * SR)): min(n, int((t + w[1]) * SR))] = True
    return m


_MEL = None


def melpow(x: np.ndarray) -> np.ndarray:  # mono -> [64, frames] power, 100 fps
    return librosa.feature.melspectrogram(y=x.astype(np.float32), sr=SR, n_fft=2048, hop_length=441, n_mels=64, power=2.0)


def rejection(P: np.ndarray, Ls: np.ndarray, onsets: list, kit: np.ndarray, rng) -> dict:
    """P: injected instrument as added to the mix [2,N]; Ls: leakage S(M+P)-S(M) [2,N]."""
    N = P.shape[1]
    onsets = np.asarray(onsets, float)
    masked = np.array([bool(((kit >= t + KIT_MASK[0]) & (kit <= t + KIT_MASK[1])).any()) for t in onsets]) if len(onsets) else np.zeros(0, bool)
    out = {"n_onsets": int(len(onsets)), "n_masked": int(masked.sum())}
    Lm, Pm = Ls.mean(0), P.mean(0)
    Mp, Ml = melpow(Pm), melpow(Lm)
    for tag, sel in (("unmasked", ~masked), ("all", np.ones_like(masked))):
        o = onsets[sel]
        if len(o) == 0:
            out[f"rej_{tag}_db"] = None; out[f"spec_rej_{tag}_db"] = None
            continue
        m = win_mask(o, N)
        out[f"rej_{tag}_db"] = db((P[:, m] ** 2).sum(), (Ls[:, m] ** 2).sum())
        fm = win_mask(o, Mp.shape[1] * 441)[::441][: Mp.shape[1]]
        ep, el = Mp[:, fm].sum(1), Ml[:, fm].sum(1)
        ok = ep > ep.max() * 1e-4
        out[f"spec_rej_{tag}_db"] = float(np.mean([db(a, b) for a, b in zip(ep[ok], el[ok])]))
        if tag == "unmasked":  # noise floor: leakage energy in windows far from every injected onset (separator nonlinearity)
            all_on = np.asarray(onsets, float)
            starts = np.arange(0.5, N / SR - 0.3, 0.27)
            free = np.array([s for s in starts if not ((all_on > s - 0.3) & (all_on < s + 0.35)).any()])
            if len(free):
                k = min(len(free), len(o))
                pick = rng.choice(free, k, replace=False)
                cm = np.zeros(N, bool)
                for s in pick:
                    cm[int(s * SR): int((s + 0.27) * SR)] = True
                le = (Ls[:, cm] ** 2).sum() * (len(o) / k)  # scaled to the same number of windows
                out["floor_db"] = db((P[:, m] ** 2).sum(), le)
    return out


def sisdr(est: np.ndarray, ref: np.ndarray) -> float:
    e, r = est.reshape(-1).astype(np.float64), ref.reshape(-1).astype(np.float64)
    a = (e * r).sum() / ((r * r).sum() + 1e-12)
    t = a * r
    return float(np.clip(10 * np.log10(((t ** 2).sum() + 1e-12) / (((e - t) ** 2).sum() + 1e-12)), -60, CAP))


def logmel_dist(est: np.ndarray, ref: np.ndarray) -> float:
    e, r = est.mean(0).astype(np.float64), ref.mean(0).astype(np.float64)
    a = (e * r).sum() / ((e * e).sum() + 1e-12)  # least-squares level match of est to ref
    Me, Mr = melpow(a * e), melpow(r)
    fl = Mr.max() * 1e-6
    return float(np.mean(np.abs(10 * np.log10((Me + fl) / (Mr + fl)))))


# ----------------------------------------------------------------------------- chart model
_MODEL = None


def chart_events(stem: np.ndarray) -> Events:
    global _MODEL
    import common
    if _MODEL is None:
        torch.set_num_threads(2)
        _MODEL = cmodel.load(str(CKPT), "cpu")
    m, ck = _MODEL
    feats = audio.features(stem.mean(0))
    probs = common.predict(m, feats, "cpu", chunk=6000, overlap=200)
    return common.decode_fast(probs, ck["thresholds"])


def near(t: np.ndarray, ref: np.ndarray, tol=TOL) -> np.ndarray:
    if len(ref) == 0 or len(t) == 0:
        return np.zeros(len(t), bool)
    ref = np.sort(ref)
    i = np.searchsorted(ref, t)
    d = np.minimum(np.abs(t - ref[np.clip(i, 0, len(ref) - 1)]), np.abs(t - ref[np.clip(i - 1, 0, len(ref) - 1)]))
    return d <= tol


def false_perc(ev: Events, meta: dict) -> dict:
    t, pads = np.asarray(ev.times, float), np.asarray(ev.pads)
    kit = np.asarray(meta["kit_times"], float)
    bad_kit = ~near(t, kit)
    out = {"n_notes": int(len(t))}
    allon = np.sort(np.concatenate([p["onsets"] for p in meta["perc"]])) if meta["perc"] else np.zeros(0)
    fp = near(t, allon) & bad_kit
    out["fp_all"] = int(fp.sum())
    out["fp_by_pad"] = [int((fp & (pads == c)).sum()) for c in range(8)]
    out["fp_by_instrument"] = {p["instrument"]: int((near(t, np.asarray(p["onsets"], float)) & bad_kit).sum()) for p in meta["perc"]}
    nat = np.asarray(meta["native_perc_times"], float)
    out["fp_native"] = int((near(t, nat) & bad_kit).sum()) if len(nat) else 0
    return out


def make_track(meta: dict):
    """Track object for the existing scorers (mdb.score / enst.score), in crop-local time; same c4 duplication as enst.tracks()."""
    t = np.asarray(meta["kit_times"], float)
    lab = np.array(meta["kit_labels"], dtype=object)
    if meta["source"] == "enst":
        c4 = lab == "c4"
        t, lab = np.concatenate([t, t[c4]]), np.concatenate([lab, np.array(["c4#ride"] * int(c4.sum()), dtype=object)])
    return SimpleNamespace(name=meta["id"], times=t, labels=lab)


def score(preds: dict, metas: list) -> dict:
    """{source: scorer result} pooled over the given items, with the repo's MDB / ENST scorers."""
    import mdb, enst
    out = {}
    for src, fn in (("mdb", mdb.score), ("enst", enst.score)):
        ms = [m for m in metas if m["source"] == src]
        if ms:
            r = fn(preds, "sep", trs=[make_track(m) for m in ms])
            out[src] = {"f1": r["f1"], "per_class_f1": {c: v["f1"] for c, v in r["per_class"].items()}, "n_ref": sum(v["n_ref"] for v in r["per_class"].values())}
    return out


# ----------------------------------------------------------------------------- run
def load_items(split):
    return sorted(json.load(open(p)) for p in []) if False else [json.load(open(p)) for p in sorted((ROOT / "bench" / split).glob("*/meta.json"))]


def separate_cached(mod, key, split, iid, tag, wavpath, ref, device):
    sd = ROOT / "stems" / key / split
    sd.mkdir(parents=True, exist_ok=True)
    f, tj = sd / f"{iid}_{tag}.wav", sd / f"{iid}_{tag}.time.json"
    if f.exists() and tj.exists():
        x, _ = sf.read(f, dtype="float32"); return x.T, json.load(open(tj))
    wav = sf.read(wavpath, dtype="float32")[0].T.copy()
    torch.manual_seed(0); np.random.seed(0)
    kw = {"ref": ref} if getattr(mod, "ORACLE", False) else {}
    if getattr(mod, "USES_GPU", True):
        import common
        with common.gpu_slot():
            t0 = time.time(); y = mod.separate_kit(wav, device, **kw); dt = time.time() - t0
    else:
        t0 = time.time(); y = mod.separate_kit(wav, device, **kw); dt = time.time() - t0
    y = np.asarray(y, np.float32)
    if y.ndim == 1: y = y[None]
    if y.shape[1] != wav.shape[1]:
        y = np.pad(y, ((0, 0), (0, max(0, wav.shape[1] - y.shape[1]))))[:, : wav.shape[1]]
    if y.shape[0] == 1: y = np.repeat(y, 2, 0)
    info = {"sec": dt, "audio_sec": wav.shape[1] / SR, "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
    sf.write(f, y.T, SR, subtype="FLOAT"); json.dump(info, open(tj, "w"))
    return y, info


def run_item(mod, key, split, meta, device):
    iid = meta["id"]
    d = ROOT / "bench" / split / iid
    ij = ROOT / "results" / "items" / key / split / f"{iid}.json"
    if ij.exists():
        return json.load(open(ij))
    ij.parent.mkdir(parents=True, exist_ok=True)
    ref = sf.read(d / "ref.wav", dtype="float32")[0].T.copy()
    Sp, ip = separate_cached(mod, key, split, iid, "perc", d / "mixperc.wav", ref, device)
    Sc, ic = separate_cached(mod, key, split, iid, "clean", d / "mix.wav", ref, device)
    rng = np.random.default_rng(7)
    Ls = Sp - Sc
    kit = np.asarray(meta["kit_times"], float)
    rej = {}
    for p in meta["perc"]:
        P = sf.read(d / f"perc_{p['instrument']}.wav", dtype="float32")[0].T
        rej[p["instrument"]] = {**rejection(P, Ls, p["onsets"], kit, rng), "group": p["group"], "style": p["style"], "level_db": p["level_db"]}
    Ptot = sf.read(d / "mixperc.wav", dtype="float32")[0].T - sf.read(d / "mix.wav", dtype="float32")[0].T
    allon = np.sort(np.concatenate([p["onsets"] for p in meta["perc"]]))
    rej_all = rejection(Ptot, Ls, allon, kit, rng)
    ev_c, ev_p = chart_events(Sc), chart_events(Sp)
    mins = meta["dur"] / 60
    fc, fp = false_perc(ev_c, meta), false_perc(ev_p, meta)
    res = {"id": iid, "source": meta["source"], "split": split, "dur": meta["dur"], "rejection_by_instrument": rej, "rejection_item": rej_all,
           "sisdr_clean": sisdr(Sc, ref), "sisdr_perc": sisdr(Sp, ref), "logmel_clean": logmel_dist(Sc, ref), "logmel_perc": logmel_dist(Sp, ref),
           "sisdr_input_mix": sisdr(sf.read(d / "mix.wav", dtype="float32")[0].T, ref),
           "false_clean": fc, "false_perc": fp,
           "fp_net_per_min": (fp["fp_all"] - fc["fp_all"]) / mins, "fp_perc_per_min": fp["fp_all"] / mins, "fp_clean_per_min": fc["fp_all"] / mins,
           "extra_notes_per_min": (fp["n_notes"] - fc["n_notes"]) / mins,
           "ev_clean": {"t": [round(float(x), 4) for x in ev_c.times], "p": [int(x) for x in ev_c.pads]},
           "ev_perc": {"t": [round(float(x), 4) for x in ev_p.times], "p": [int(x) for x in ev_p.pads]},
           "time_sec": ip["sec"] + ic["sec"], "time_audio_sec": 2 * meta["dur"], "rss_mb": max(ip["rss_mb"], ic["rss_mb"])}
    json.dump(res, open(ij, "w"))
    return res


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def aggregate(key, split, items, metas, name):
    ev = lambda r, c: SimpleNamespace(times=np.array(r[f"ev_{c}"]["t"]), pads=np.array(r[f"ev_{c}"]["p"], dtype=int), probs=None)
    f1c = score({r["id"]: ev(r, "clean") for r in items}, metas)
    f1p = score({r["id"]: ev(r, "perc") for r in items}, metas)
    agg = {"cand": key, "name": name, "split": split, "n_items": len(items), "minutes": sum(r["dur"] for r in items) / 60}
    ents = [(i, r) for r in items for i, r in [(r, r)] ]
    entries = [(n, v, r) for r in items for n, v in r["rejection_by_instrument"].items()]
    for tag in ("unmasked", "all"):
        agg[f"rej_{tag}_db_mean_over_instrument_entries"] = mean([v[f"rej_{tag}_db"] for _, v, _ in entries])
        agg[f"rej_{tag}_db_median"] = float(np.median([v[f"rej_{tag}_db"] for _, v, _ in entries if v[f"rej_{tag}_db"] is not None]))
        agg[f"spec_rej_{tag}_db_mean"] = mean([v[f"spec_rej_{tag}_db"] for _, v, _ in entries])
    agg["floor_db_mean"] = mean([v.get("floor_db") for _, v, _ in entries])
    agg["rej_item_unmasked_db_mean"] = mean([r["rejection_item"]["rej_unmasked_db"] for r in items])
    for gname, sel in (("group", lambda n, v: v["group"]), ("instrument", lambda n, v: n), ("style", lambda n, v: "sync" if v["style"].startswith("sync") else "free"),
                       ("level", lambda n, v: "loud(>-3dB)" if v["level_db"] > -3 else ("mid(-6..-3)" if v["level_db"] > -6 else "quiet(<-6dB)"))):
        g = {}
        for n, v, _ in entries:
            g.setdefault(sel(n, v), []).append(v)
        agg[f"rej_unmasked_db_by_{gname}"] = {k: {"mean": mean([x["rej_unmasked_db"] for x in vs]), "spec_mean": mean([x["spec_rej_unmasked_db"] for x in vs]), "n": len(vs)} for k, vs in sorted(g.items())}
    agg["sisdr_clean_mean"], agg["sisdr_perc_mean"] = mean([r["sisdr_clean"] for r in items]), mean([r["sisdr_perc"] for r in items])
    agg["sisdr_delta_perc_minus_clean"] = agg["sisdr_perc_mean"] - agg["sisdr_clean_mean"]
    agg["sisdr_input_mix_mean"] = mean([r["sisdr_input_mix"] for r in items])
    agg["logmel_clean_mean"], agg["logmel_perc_mean"] = mean([r["logmel_clean"] for r in items]), mean([r["logmel_perc"] for r in items])
    agg["f1_clean"], agg["f1_perc"] = f1c, f1p
    agg["f1_clean_mean_of_datasets"] = mean([v["f1"] for v in f1c.values()])
    agg["f1_perc_mean_of_datasets"] = mean([v["f1"] for v in f1p.values()])
    agg["fp_perc_per_min"] = mean([r["fp_perc_per_min"] for r in items])
    agg["fp_clean_per_min"] = mean([r["fp_clean_per_min"] for r in items])
    agg["fp_net_per_min"] = agg["fp_perc_per_min"] - agg["fp_clean_per_min"]
    agg["extra_notes_per_min"] = mean([r["extra_notes_per_min"] for r in items])
    agg["fp_native_perc_notes_clean_total"] = sum(r["false_clean"]["fp_native"] for r in items)
    byi = {}
    for r in items:
        mins = r["dur"] / 60
        for n, c in r["false_perc"]["fp_by_instrument"].items():
            byi.setdefault(n, []).append((c - r["false_clean"]["fp_by_instrument"].get(n, 0)) / mins)
    agg["fp_net_per_min_by_instrument"] = {k: mean(v) for k, v in sorted(byi.items())}
    pads = np.array([r["false_perc"]["fp_by_pad"] for r in items]).sum(0) - np.array([r["false_clean"]["fp_by_pad"] for r in items]).sum(0)
    agg["fp_net_by_pad_total_kick_snare_yT_yC_bT_bC_gT_gC"] = pads.tolist()
    agg["runtime_sec_per_audio_min"] = sum(r["time_sec"] for r in items) / (sum(r["time_audio_sec"] for r in items) / 60)
    agg["peak_rss_mb"] = max(r["rss_mb"] for r in items)
    base = ROOT / "results" / f"baseline_{split}.json"
    if key != "baseline" and base.exists() and len(items) == json.load(open(base))["n_items"]:
        b = json.load(open(base))
        agg["delta_f1_clean_vs_baseline"] = {k: f1c[k]["f1"] - b["f1_clean"][k]["f1"] for k in f1c if k in b["f1_clean"]}
        agg["delta_f1_perc_vs_baseline"] = {k: f1p[k]["f1"] - b["f1_perc"][k]["f1"] for k in f1p if k in b["f1_perc"]}
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True); ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--limit", type=int); ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    mod = importlib.import_module(f"cand_{a.cand}")
    metas = load_items(a.split)[: a.limit]
    items = []
    for m in metas:
        t0 = time.time()
        r = run_item(mod, a.cand, a.split, m, a.device)
        items.append(r)
        print(f"[{a.cand}/{a.split}] {m['id']} {m['source']} {time.time() - t0:.0f}s rej_item {r['rejection_item']['rej_unmasked_db']} "
              f"sisdr {r['sisdr_clean']:.1f}->{r['sisdr_perc']:.1f} fp/min {r['fp_perc_per_min']:.1f} (clean {r['fp_clean_per_min']:.1f})", flush=True)
    agg = aggregate(a.cand, a.split, items, metas, mod.NAME)
    out = ROOT / "results" / (f"{a.cand}_{a.split}.json" if a.limit is None else f"{a.cand}_{a.split}_limit{a.limit}.json")
    json.dump(agg, open(out, "w"), indent=1)
    print(json.dumps({k: v for k, v in agg.items() if not k.startswith("rej_unmasked_db_by")}, indent=1)); print("wrote", out)


if __name__ == "__main__":
    main()
