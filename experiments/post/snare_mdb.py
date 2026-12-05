"""REPORT-ONLY: what the snare stage does to MDB Drums (23 real tracks, true labels; SDG = ghost snare). Nothing is tuned here.
For A and B: probs on the Demucs drum stem features, decode, beats from Beat This! on the full mix, quantise, apply post_snare, then count
predicted snares by the MDB label they hit within 50 ms: required snare (SD,SDB,SDF,SDD,SDNS,SST), SDG ghost snare, or nothing (phantom)."""
import sys; sys.path.insert(0, "experiments/post")
import os, json, pickle
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2")
from snare_lib import *
import common
from common import gpu_slot
from instr import mdb
import chartgen.post_snare as ps
from chartgen.post import GHOST, Ctx
from chartgen import audio
from chartgen.model import load
from chartgen.tempo import track_beats
SRC = config.DATA_ROOT / "instruments" / "mdb" / "MDB Drums"
REQS = {"SD", "SDB", "SDF", "SDD", "SDNS", "SST"}

def beats_for(name):
    f = OUT / "mdb_beats.pkl"
    cache = pickle.load(open(f, "rb")) if f.exists() else {}
    if name not in cache:
        mix = audio.load_audio(SRC / "audio" / "full_mix" / f"{name}_MIX.wav")
        cache[name] = track_beats(mix); pickle.dump(cache, open(f, "wb"))
    return cache[name]

if __name__ == "__main__":
    trs = mdb.tracks("sep"); out = {}
    for key in ("A", "B"):
        th = thresholds(key)
        with gpu_slot():
            model, _ = load(CK[key], audio.best_device())
            P = {tr.name: common.predict(model, tr.feats, audio.best_device()) for tr in trs}
            del model
        agg = dict(tracks=0, n_sd_ref=0, n_sdg_ref=0)
        for k in ("kept_normal", "kept_ghost", "dropped"):
            for lab in ("req", "sdg", "none"): agg[f"{k}_{lab}"] = 0
        for tr in trs:
            probs = P[tr.name]; ev = decode(probs, th)
            b, db = beats_for(tr.name); end = tr.n_frames / 100
            grid = build_grid(b, db, end); ticks = quantize(ev.times, ev.pads, grid)
            notes = []; seen = set()
            for t, tk, p, pr in zip(ev.times, ticks, ev.pads, ev.probs):
                if (int(tk), int(p)) in seen: continue
                seen.add((int(tk), int(p))); notes.append(PNote(int(tk), float(t), Pad(int(p)), float(pr)))
            notes = sort_notes(notes)
            ctx = Ctx(probs=probs, feats=tr.feats, drums_mono=None, grid=grid, thresholds=th)
            res = ps.apply(notes, ctx)
            lab = np.array([str(x) for x in tr.labels]); tt = np.asarray(tr.times)
            def cls(t):
                near = [(abs(tt[i] - t), lab[i]) for i in np.flatnonzero(np.abs(tt - t) <= 0.05) if lab[i] in REQS or lab[i] == "SDG"]
                if not near: return "none"
                l = min(near)[1]; return "sdg" if l == "SDG" else "req"
            kept = {(n.tick, int(n.pad)): n for n in res}
            for n in notes:
                if n.pad != Pad.SNARE: continue
                k = kept.get((n.tick, 1))
                grp = "dropped" if k is None else ("kept_ghost" if k.dyn == GHOST else "kept_normal")
                agg[f"{grp}_{cls(n.time)}"] += 1
            agg["tracks"] += 1; agg["n_sd_ref"] += int(np.isin(lab, list(REQS)).sum()); agg["n_sdg_ref"] += int((lab == "SDG").sum())
        out[key] = agg; print(key, json.dumps(agg), flush=True)
    json.dump(out, open(OUT / "mdb_report.json", "w"), indent=1)
