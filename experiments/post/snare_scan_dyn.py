"""Count corpus charts that use drum dynamics (.chart notes 34-38 accent / 40-44 ghost; .mid ENABLE_CHART_DYNAMICS + velocity 1/127).
Scans all ok corpus records' notes.chart / notes.mid (expert drums). Output: /Volumes/maxone/chartgen/post/snare/dyn_scan.json"""
import sys, json, re, io, collections
from pathlib import Path
from multiprocessing import Pool
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from chartgen import config
from chartgen.dataset import ok_records
from chartgen.sng import SngPackage
import mido

OUT = config.DATA_ROOT / "post" / "snare"

def scan(md5):
    r = {"md5": md5}
    try:
        pkg = SngPackage(config.RAW_DIR / f"{md5}.sng")
        ini = pkg.song_ini()
        r["ini_keys"] = [k for k in ini if k.lower() in ("pro_drums", "five_lane_drums", "drum_type", "diff_drums", "diff_drums_real")]
        names = {Path(n).name.lower(): n for n in pkg.files}
        if "notes.mid" in names:
            r["fmt"] = "mid"
            mid = mido.MidiFile(file=io.BytesIO(pkg.read(names["notes.mid"])), clip=True)
            for tr in mid.tracks:
                if tr.name.strip().upper() != "PART DRUMS":
                    continue
                en = any(m.type in ("text", "marker", "lyrics") and "ENABLE_CHART_DYNAMICS" in m.text.upper() for m in tr)
                r["enable"] = en
                c = collections.Counter()
                vel = collections.Counter()
                for m in tr:
                    if m.type == "note_on" and m.velocity > 0 and 96 <= m.note <= 100:
                        v = "ghost" if m.velocity == 1 else "accent" if m.velocity == 127 else "normal"
                        c[(m.note - 96, v)] += 1
                        vel[m.velocity] += 1
                r["mid"] = {f"{k[0]}_{k[1]}": v for k, v in c.items()}
                r["vels"] = dict(vel.most_common(6))
        elif "notes.chart" in names:
            r["fmt"] = "chart"
            txt = pkg.read(names["notes.chart"]).decode("utf-8", "replace")
            cur = None; c = collections.Counter(); ev = False
            for line in txt.splitlines():
                line = line.strip()
                if line.startswith("["):
                    cur = line[1:-1]; continue
                if cur == "ExpertDrums":
                    p = line.split("=")
                    if len(p) == 2:
                        q = p[1].split()
                        if q and q[0] == "N":
                            n = int(q[1])
                            if 34 <= n <= 38 or 40 <= n <= 44 or n in (1,2,3,4,5,66,67,68):
                                c[n] += 1
                elif cur == "Events" and "ENABLE_CHART_DYNAMICS" in line.upper():
                    ev = True
            r["chart"] = dict(c); r["enable"] = ev
    except Exception as e:
        r["err"] = repr(e)
    return r

if __name__ == "__main__":
    recs = ok_records()
    with Pool(3) as p:
        res = p.map(scan, [x["md5"] for x in recs], chunksize=20)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dyn_scan.json").write_text(json.dumps(res))
    print(len(res), "scanned", sum("err" in r for r in res), "errors")
