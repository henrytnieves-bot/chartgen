"""No-signal consensus misses of crash-like cymbals (bg_cym) and toms: what the model emits, stem loudness vs the song's other hits,
concentration by song, and the same measure from the full mix for a sample. CPU only."""
import sys, pickle, json, os, shutil, collections, subprocess
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "src")
import numpy as np
from pathlib import Path
from common import Corpus
from chartgen import audio, config
from chartgen.sng import SngPackage
from cons_build import LEVELS, CLASS_NAMES
OUT = "/Volumes/maxone/chartgen/capacity/cons/"
D = pickle.load(open(OUT + "eval.pkl", "rb")); res, TH = D["res"], D["TH"]; units = pickle.load(open(OUT + "units.pkl", "rb"))["units"]
LV = "merged"; NAMES = CLASS_NAMES[LV]; GROUPS = {"bg_cym": 5, "tom": (2, 4)}  # classes of the merged level
fb = audio._adtof_processor().filterbank; fr = (fb * (np.arange(fb.shape[1]) * 44100 / 2048)[None]).sum(1) / np.maximum(fb.sum(1), 1e-9)
BANDS = {"bg_cym": np.nonzero(fr >= 5000)[0], "tom": np.nonzero((fr >= 80) & (fr <= 400))[0]}
print("bands", {k: (len(v), float(fr[v].min()), float(fr[v].max())) for k, v in BANDS.items()})

def measures(feats, t, bands):
    """rise (peak of t-1..t+3 minus baseline t-8..t-4) and sustain (mean t+8..t+30 minus baseline), band-averaged log feature units."""
    e = feats[:, bands].mean(1); T = len(e); cs = np.r_[0, np.cumsum(e)]
    def mean(a, b):  # mean over frames [a, b] inclusive, clipped
        a = np.clip(a, 0, T - 1); b = np.clip(b, 0, T - 1); return (cs[b + 1] - cs[a]) / (b - a + 1)
    f = np.clip(np.round(t * 100).astype(int), 0, T - 1)
    base = mean(f - 8, f - 4); pk = np.max([e[np.clip(f + k, 0, T - 1)] for k in range(-1, 4)], axis=0)
    return pk - base, mean(f + 8, f + 30) - base
def background(feats, bands, human_t, n=4000, rng=np.random.default_rng(0)):
    """rise/sustain at random frames >=0.15 s from every human note (consensus or contested)."""
    T = len(feats); ok = np.ones(T, bool)
    for t in human_t: ok[max(0, int(t * 100) - 15): int(t * 100) + 16] = False
    fr_ = np.nonzero(ok)[0]; fr_ = fr_[(fr_ > 20) & (fr_ < T - 40)]
    if len(fr_) == 0: return np.zeros(0), np.zeros(0)
    return measures(feats, rng.choice(fr_, min(n, len(fr_)), replace=False) / 100, bands)
def emit_class(m):
    if m == 0: return "nothing"
    if m & 2: return "snare"
    if m & 8: return "hi-hat(y_cym)"
    if m & ~1 & ~2 & ~8: return "other tom/cym"
    return "kick only"

c = Corpus(); by = {s["md5"]: s for s in c.songs}
# ---- per consensus note (merged level) measures from the drum-stem features
mer = {}  # (unit) -> dict(group-> idx array, rise, sus, rise_bg(array), sus_bg)
stem = {}
for ui, u in enumerate(units):
    feats = c.song_feats(by[u["md5"]]); s = u[LV]; human = np.r_[s["cons_t"], s["cont_t"]]
    stem[ui] = {}
    for g, cl in GROUPS.items():
        sel = np.nonzero(np.isin(s["cons_c"], cl))[0]
        rise, sus = measures(feats, s["cons_t"][sel], BANDS[g]); bg = background(feats, BANDS[g], human)
        stem[ui][g] = dict(sel=sel, rise=rise, sus=sus, bg_rise=bg[0], bg_sus=bg[1])
# index of consensus notes in eval arrays: eval concatenates units in order, so offsets
def offsets(mn):
    co = res[mn][LV]["cons"]; return {ui: np.nonzero(co["unit"] == ui)[0] for ui in range(len(units))}

def analyse(measure_of, label):
    """measure_of(ui, g) -> dict(rise, sus, bg_rise, bg_sus) aligned with stem[ui][g]['sel']."""
    out = {}
    for mn in "ABS":
        co = res[mn][LV]["cons"]; off = offsets(mn); out[mn] = {}
        for g, cl in GROUPS.items():
            pads = [p for p in range(8) if LEVELS[LV][p] in (cl if isinstance(cl, tuple) else (cl,))]
            rows = []
            for ui in range(len(units)):
                S = stem[ui][g]; M = measure_of(ui, g)
                if M is None: continue
                ix = off[ui][S["sel"]]; found = co["found"][ix]; pk = co["peak8"][ix][:, pads].max(1); em = co["emit"][ix]
                ref = found.sum() >= 10
                medr = np.median(M["rise"][found]) if ref else np.nan; meds = np.median(M["sus"][found]) if ref else np.nan
                for k in range(len(ix)):
                    rows.append(dict(unit=ui, found=bool(found[k]), nosig=bool((~found[k]) & (pk[k] < 0.05)), peak=float(pk[k]), emit=emit_class(int(em[k])),
                                     rise=float(M["rise"][k]), sus=float(M["sus"][k]), rel_rise=float(M["rise"][k] / medr) if ref and medr > 0 else np.nan,
                                     rel_sus=float(M["sus"][k] / meds) if ref and meds > 0 else np.nan,
                                     rank_bg_rise=float((M["bg_rise"] < M["rise"][k]).mean()) if len(M["bg_rise"]) else np.nan))
            out[mn][g] = rows
    return out

def summarise(out, label, P):
    P(f"\n########## {label} ##########")
    for mn in "ABS":
        for g in GROUPS:
            R = out[mn][g]; ns = [r for r in R if r["nosig"]]; fd = [r for r in R if r["found"]]
            P(f"\n[{mn}] {g}: consensus notes {len(R)}, found {len(fd)}, no-signal misses (peak<0.05) {len(ns)} ({1000 * len(ns) / max(1, len(R)):.1f}/1000)")
            if not ns: continue
            cnt = collections.Counter(r["emit"] for r in ns); P("   model output within 50 ms of the missed hit:", {k: f"{v} ({v / len(ns):.0%})" for k, v in cnt.most_common()})
            q = lambda xs, p: float(np.nanpercentile(xs, p)) if len(xs) else float("nan")
            for key in ("rel_rise", "rel_sus", "rank_bg_rise"):
                a = [r[key] for r in ns]; b = [r[key] for r in fd]
                P(f"   {key}: no-signal misses median {q(a, 50):.2f} (IQR {q(a, 25):.2f}-{q(a, 75):.2f}) | found notes median {q(b, 50):.2f} (IQR {q(b, 25):.2f}-{q(b, 75):.2f})")
            P(f"   frac of no-signal misses with rise below the 90th pct of that song's non-hit frames: {np.nanmean([r['rank_bg_rise'] < 0.9 for r in ns]):.2f}  (found notes: {np.nanmean([r['rank_bg_rise'] < 0.9 for r in fd]):.2f})")
            P(f"   frac with rel_rise<0.25 (quarter of the song's typical found hit): {np.nanmean([r['rel_rise'] < 0.25 for r in ns]):.2f} (found {np.nanmean([r['rel_rise'] < 0.25 for r in fd]):.2f}); rel_rise>=0.75: {np.nanmean([r['rel_rise'] >= 0.75 for r in ns]):.2f} (found {np.nanmean([r['rel_rise'] >= 0.75 for r in fd]):.2f})")
            sc = collections.Counter(r["unit"] for r in ns); tot = collections.Counter(r["unit"] for r in R)
            top = sc.most_common(6); P("   concentration: songs with >=1 no-signal miss:", len(sc), "of", len({r['unit'] for r in R}), "; top-3 songs hold", f"{sum(v for _, v in top[:3]) / len(ns):.0%}", "top-5", f"{sum(v for _, v in top[:5]) / len(ns):.0%}")
            P("   top songs (unit: nosig/consensus, artist - name):", "; ".join(f"{u}: {v}/{tot[u]} {units[u]['artist'][:18]} - {units[u]['name'][:22]}" for u, v in top))
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); lines.append(s)
O1 = analyse(lambda ui, g: stem[ui][g], "stem")
summarise(O1, "DRUM-STEM FEATURES (corpus cache)", P)
pickle.dump(O1, open(OUT + "diag_stem.pkl", "wb"))

# ---- mix features for a sample of songs: pick songs with most A no-signal misses (+ 4 others)
nsA = collections.Counter(r["unit"] for g in GROUPS for r in O1["A"][g] if r["nosig"])
pick = [u for u, _ in nsA.most_common(8)]
rest = [u for u in range(len(units)) if u not in pick and nsA.get(u, 0) > 0]; pick += rest[:4]
P("\nmix sample units:", pick)
mixM = {}; align = []
for ui in pick:
    md5 = units[ui]["md5"]; work = Path(config.DATA_ROOT / "tmp" / ("cons_" + md5)); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    try:
        pkg = SngPackage(config.DATA_ROOT / "raw" / f"{md5}.sng")
        names = [n for n in pkg.files if Path(n).suffix.lower() in audio.AUDIO_EXT]; pkg.extract(work, only=set(names))
        stems = audio.audio_stems(work); mix = audio.load_audio(audio.mix_to_wav(stems, work / "mix.wav")); mf = audio.features(mix.mean(0))
    finally: shutil.rmtree(work, ignore_errors=True)
    sf = c.song_feats(by[md5]); n = min(len(sf), len(mf)); hb = BANDS["bg_cym"]
    fx = lambda x: np.maximum(np.diff(x[:n][:, hb].mean(1)), 0); a, b = fx(sf), fx(mf)
    lags = range(-6, 7); cc = [np.corrcoef(a[max(0, k):len(a) + min(0, k)], b[max(0, -k):len(b) + min(0, -k)])[0, 1] for k in lags]
    align.append((ui, len(sf), len(mf), int(list(lags)[int(np.argmax(cc))]), float(max(cc))))
    s = units[ui][LV]; human = np.r_[s["cons_t"], s["cont_t"]]; mixM[ui] = {}
    for g in GROUPS:
        S = stem[ui][g]; r, su = measures(mf, s["cons_t"][S["sel"]], BANDS[g]); bg = background(mf, BANDS[g], human); mixM[ui][g] = dict(rise=r, sus=su, bg_rise=bg[0], bg_sus=bg[1])
P("alignment stem-vs-mix high-band flux xcorr (unit, frames_stem, frames_mix, best lag in frames, corr at best lag):", align)
O2 = analyse(lambda ui, g: mixM.get(ui, {}).get(g), "mix")
summarise(O2, "FULL MIX FEATURES (same songs, same notes; sample units only)", P)
# paired comparison on the same no-signal misses (model A)
P("\nPAIRED stem vs mix, model A no-signal misses in the sample songs:")
for g in GROUPS:
    a = [(r1, r2) for r1, r2 in zip(O1["A"][g], [None] * 0)]
for g in GROUPS:
    S = {(r["unit"], i): r for i, r in enumerate([r for r in O1["A"][g] if r["unit"] in mixM])}; Mx = [r for r in O2["A"][g]]
    St = [r for r in O1["A"][g] if r["unit"] in mixM]
    assert len(St) == len(Mx)
    ns = [(s_, m_) for s_, m_ in zip(St, Mx) if s_["nosig"]]
    if ns:
        P(f"  {g}: n={len(ns)}  rank_bg_rise stem median {np.nanmedian([s_['rank_bg_rise'] for s_, _ in ns]):.2f} vs mix median {np.nanmedian([m_['rank_bg_rise'] for _, m_ in ns]):.2f}; "
          f"rel_rise stem {np.nanmedian([s_['rel_rise'] for s_, _ in ns]):.2f} vs mix {np.nanmedian([m_['rel_rise'] for _, m_ in ns]):.2f}; "
          f"frac stem rank<0.9 {np.nanmean([s_['rank_bg_rise'] < 0.9 for s_, _ in ns]):.2f} -> of those mix rank>=0.9: {np.nanmean([m_['rank_bg_rise'] >= 0.9 for s_, m_ in ns if s_['rank_bg_rise'] < 0.9]) if any(s_['rank_bg_rise'] < 0.9 for s_, _ in ns) else float('nan'):.2f}")
open(OUT + "diag.txt", "w").write("\n".join(lines))
