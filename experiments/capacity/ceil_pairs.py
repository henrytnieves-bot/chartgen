"""Step 1: find same-song / different-charter pairs on disk, parse Expert drums + dynamics, onset envelopes.
Output: /Volumes/maxone/chartgen/capacity/ceil/{cands.json, charts.pkl, env/<md5>.npy}. No training, no GPU."""
import sys, os, re, json, itertools, collections, pickle, shutil, difflib, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/src")
from chartgen.sng import SngPackage
from chartgen.charts import load_chart_folder
from chartgen import audio, config

ROOT = Path("/Volumes/maxone/chartgen"); OUT = ROOT / "capacity/ceil"; (OUT / "env").mkdir(parents=True, exist_ok=True)
RAW = ROOT / "raw"
rows = [json.loads(l) for l in open(ROOT / "manifest.jsonl")]
raw = {f[:-4] for f in os.listdir(RAW) if f.endswith(".sng")}
proc = {}
for l in open(ROOT / "processed/index.jsonl"):
    r = json.loads(l); proc[r["md5"]] = r["status"]

def norm(s):
    s = (s or "").lower(); s = re.sub(r"\(.*?\)|\[.*?\]", "", s); s = re.sub(r"\b(feat|ft)\b.*", "", s)
    s = s.replace("&", "and"); s = re.sub(r"\bthe\b", "", s)
    return re.sub(r"[^a-z0-9]", "", s)
def tokens(c):
    return {t for t in re.split(r"[,&/+;]|\band\b|\s-\s", (c or "").lower()) for t in [re.sub(r"[^a-z0-9]", "", t)] if t}
def has_drums(r): return (r.get("diff_drums_real", -1) or -1) >= 0 or (r.get("diff_drums", -1) or -1) >= 0

# ---- candidate pairs (exact normalised artist+title, then fuzzy)
g = collections.defaultdict(list)
for r in rows: g[(norm(r["artist"]), norm(r["name"]))].append(r)
pairs = {}
stats = collections.Counter()
def add(a, b, how):
    k = tuple(sorted((a["md5"], b["md5"])))
    if k in pairs: return
    if a["md5"] == b["md5"]: return
    stats["listed_" + how] += 1
    ta, tb = tokens(a["charter"]), tokens(b["charter"])
    indep = not (ta & tb) and bool(ta) and bool(tb)
    pairs[k] = dict(a=a["md5"], b=b["md5"], how=how, indep=indep, charter_a=a["charter"], charter_b=b["charter"],
                    artist=a["artist"], name=a["name"], name_b=b["name"], artist_b=b["artist"],
                    len_a=a["song_length"], len_b=b["song_length"], dl=(a["md5"] in raw and b["md5"] in raw),
                    drums=has_drums(a) and has_drums(b))
for k, v in g.items():
    for a, b in itertools.combinations(v, 2): add(a, b, "exact")
# fuzzy: same normalised title, artist ratio>=0.8 or containment, lengths within 2 s
bt = collections.defaultdict(list)
for r in rows: bt[norm(r["name"])].append(r)
for t, v in bt.items():
    if len(t) < 3 or len(v) < 2: continue
    for a, b in itertools.combinations(v, 2):
        na, nb = norm(a["artist"]), norm(b["artist"])
        if na == nb: continue
        if (difflib.SequenceMatcher(None, na, nb).ratio() >= 0.8 or na in nb or nb in na) and abs((a["song_length"] or 0) - (b["song_length"] or 0)) < 2000:
            add(a, b, "fuzzy_artist")
# fuzzy title: same artist, titles ratio>=0.85
ba = collections.defaultdict(list)
for r in rows: ba[norm(r["artist"])].append(r)
for t, v in ba.items():
    if len(v) < 2: continue
    for a, b in itertools.combinations(v, 2):
        na, nb = norm(a["name"]), norm(b["name"])
        if na != nb and difflib.SequenceMatcher(None, na, nb).ratio() >= 0.85 and abs((a["song_length"] or 0) - (b["song_length"] or 0)) < 2000:
            add(a, b, "fuzzy_title")
pl = list(pairs.values())
summ = dict(total_listed=len(pl), by_how=dict(stats),
            same_charter_tokens=sum(not p["indep"] for p in pl), indep=sum(p["indep"] for p in pl),
            indep_both_downloaded=sum(p["indep"] and p["dl"] for p in pl),
            indep_dl_drums=sum(p["indep"] and p["dl"] and p["drums"] for p in pl),
            indep_dl_drums_both_processed_ok=sum(p["indep"] and p["dl"] and p["drums"] and proc.get(p["a"]) == "ok" and proc.get(p["b"]) == "ok" for p in pl),
            indep_not_downloaded=sum(p["indep"] and not p["dl"] for p in pl),
            manifest_rows=len(rows), rows_in_raw=sum(r["md5"] in raw for r in rows), processed_ok=sum(v == "ok" for v in proc.values()))
print(summ); json.dump(dict(summary=summ, pairs=pl), open(OUT / "cands.json", "w"))

# ---- parse the charts of every indep+dl+drums pair
need = sorted({m for p in pl if p["indep"] and p["dl"] and p["drums"] for m in (p["a"], p["b"])})
print("charts to parse", len(need), flush=True)
chart_pkl = OUT / "charts.pkl"
done = pickle.load(open(chart_pkl, "rb")) if chart_pkl.exists() else {}
def dyn_scan(folder, ini):
    """count ghost/accent in Expert drums. .chart: notes 34-38 accent, 40-44 ghost; .mid: velocity 1/127 w/ ENABLE_CHART_DYNAMICS"""
    import mido
    files = {p.name.lower(): p for p in folder.iterdir()}
    if "notes.mid" in files:
        mid = mido.MidiFile(str(files["notes.mid"]), clip=True); en = False; ghost = acc = 0; n = 0
        for tr in mid.tracks:
            if tr.name.strip().upper() != "PART DRUMS": continue
            for m in tr:
                if m.type in ("text", "lyrics", "marker") and "ENABLE_CHART_DYNAMICS" in m.text: en = True
        for tr in mid.tracks:
            if tr.name.strip().upper() != "PART DRUMS": continue
            for m in tr:
                if m.type == "note_on" and m.velocity > 0 and 97 <= m.note <= 100:
                    n += 1; ghost += m.velocity == 1; acc += m.velocity == 127
        return dict(fmt="mid", dyn_enabled=en, ghost=int(ghost) if en else 0, accent=int(acc) if en else 0)
    txt = files["notes.chart"].read_text(encoding="utf-8", errors="replace")
    m = re.search(r"\[ExpertDrums\]\s*\{(.*?)\}", txt, re.S)
    gh = ac = 0
    if m:
        for mm in re.finditer(r"=\s*N\s+(\d+)\s", m.group(1)):
            v = int(mm.group(1)); ac += 34 <= v <= 38; gh += 40 <= v <= 44
    return dict(fmt="chart", dyn_enabled=bool(gh or ac), ghost=gh, accent=ac)
for i, md5 in enumerate(need):
    if md5 in done: continue
    work = OUT / "tmp" / md5
    try:
        shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
        pkg = SngPackage(RAW / f"{md5}.sng"); ini = pkg.song_ini()
        names = [n for n in pkg.files if Path(n).name.lower() in ("notes.mid", "notes.chart") or Path(n).suffix.lower() in audio.AUDIO_EXT]
        pkg.extract(work, only=set(names))
        ch = load_chart_folder(work, ini, "expert")
        rec = dict(md5=md5, ok=ch is not None and len(ch.times) >= 100, ini={k: ini.get(k) for k in ("artist", "name", "charter", "delay", "pro_drums", "five_lane_drums", "song_length")})
        if ch is not None:
            rec.update(times=ch.times, pads=ch.pads, kick2x=ch.kick2x, tempo_nsig=len(ch.tempo.tempos) if hasattr(ch.tempo, "tempos") else None, **dyn_scan(work, ini))
        # onset envelope of the summed audio (full mix)
        if rec["ok"] and not (OUT / "env" / f"{md5}.npy").exists():
            st = audio.audio_stems(work)
            if st:
                mix = None
                for s in st:
                    x = audio.load_audio(s, sr=22050, mono=True)[0]
                    if mix is None: mix = x
                    else:
                        n = max(len(mix), len(x)); mix = np.pad(mix, (0, n - len(mix))); mix[:len(x)] += x
                env = audio.onset_envelope(mix, sr=22050) if False else None
                import librosa
                e = librosa.onset.onset_strength(y=mix, sr=22050, hop_length=220, n_fft=1024, lag=1, max_size=3)  # ~100.2 fps; resample to 100fps below
                tt = np.arange(len(e)) * 220 / 22050; grid = np.arange(0, tt[-1], 0.01)
                e = np.interp(grid, tt, e); e = e / (np.percentile(e, 99.5) + 1e-8)
                np.save(OUT / "env" / f"{md5}.npy", np.clip(e, 0, 1).astype(np.float32))
                rec["audio_sec"] = len(mix) / 22050
        done[md5] = rec
    except Exception as e:
        done[md5] = dict(md5=md5, ok=False, err=f"{type(e).__name__}: {e}")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if i % 20 == 0:
        print(i, len(need), flush=True); pickle.dump(done, open(chart_pkl, "wb"))
pickle.dump(done, open(chart_pkl, "wb")); print("done", sum(d["ok"] for d in done.values()), "ok of", len(done))
