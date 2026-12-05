"""Round trip: write a small chart with ghost / accent notes, read the file back, check modifier lines and parse_dot_chart."""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from chartgen.charts import TickNote, write_dot_chart, parse_dot_chart, DYN_GHOST, DYN_ACCENT
from chartgen.labels import Pad
from chartgen.difficulty import reduce

notes = [TickNote(0, Pad.KICK), TickNote(192, Pad.SNARE), TickNote(288, Pad.SNARE, DYN_GHOST), TickNote(384, Pad.SNARE, DYN_ACCENT),
         TickNote(384, Pad.Y_CYM), TickNote(480, Pad.G_CYM, DYN_ACCENT), TickNote(576, Pad.SNARE, DYN_GHOST)]
tracks = {"expert": notes, **{l: reduce(notes, l) for l in ("hard", "medium", "easy")}}
with tempfile.TemporaryDirectory() as d:
    p = Path(d) / "notes.chart"
    write_dot_chart(p, {"name": "t", "artist": "t"}, 192, [(0, 120.0)], [(0, 4, 4)], tracks)
    txt = p.read_text()
    print(txt[txt.index("[ExpertDrums]"):txt.index("[HardDrums]")])
    exp = {(288, "N 40 0"), (384, "N 34 0"), (480, "N 37 0"), (576, "N 40 0")}
    got = {(int(l.split("=")[0]), l.split("=")[1].strip()) for l in txt[txt.index("[ExpertDrums]"):txt.index("[HardDrums]")].splitlines() if "=" in l}
    for e in exp: assert e in got, e
    assert (192, "N 40 0") not in got and (192, "N 34 0") not in got
    for lvl in ("hard", "medium", "easy"):
        sec = txt[txt.index(f"[{lvl.capitalize()}Drums]"):]
        print(lvl, [l.strip() for l in sec.split("}")[0].splitlines() if "N 34" in l or "N 40" in l or "N 37" in l])
    ch = parse_dot_chart(p)
    assert len(ch.times) == 7, len(ch.times)  # modifiers must not become notes
print("ROUNDTRIP OK")
