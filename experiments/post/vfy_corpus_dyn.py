import sys, glob, collections
sys.path.insert(0, "src"); sys.path.insert(0, "experiments/post")
from pathlib import Path
from chartgen.sng import SngPackage
from vfy_modlines import scan
tot = collections.Counter(); songs = 0
fs = sorted(glob.glob("/Volumes/maxone/chartgen/raw/*.sng"))[::15][:400]
for f in fs:
    try:
        pkg = SngPackage(Path(f)); names = {Path(n).name.lower(): n for n in pkg.files}
        if "notes.chart" not in names: continue
        txt = pkg.read(names["notes.chart"]).decode("utf-8", "replace")
    except Exception: continue
    r = scan(txt).get("ExpertDrums")
    if not r: continue
    songs += 1
    if r[0]: tot["songs_with_mods"] += 1
    for k, v in r[0].items(): tot[k] += v
    tot["orphan"] += r[1]
print(songs, dict(tot))
