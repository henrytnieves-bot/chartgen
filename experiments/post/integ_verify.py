import sys, collections
from pathlib import Path
from chartgen.charts import parse_dot_chart
from chartgen.labels import Pad
R = Path("test_charts/out")
for v3 in sorted(R.glob("* (chartgen v3)")):
    v2 = R / v3.name.replace("v3", "v2")
    print("==", v3.name)
    for tag, d in (("v2", v2), ("v3", v3)):
        r = parse_dot_chart(d / "notes.chart")
        print(tag, type(r).__name__, end=" ")
        ch = r if not isinstance(r, dict) else r
        try:
            x = r["expert"] if isinstance(r, dict) else r
            print(len(x.pads) if hasattr(x, "pads") else len(x))
            if hasattr(x, "pads"):
                c = collections.Counter(int(p) for p in x.pads); print("   ", {Pad(k).name: c[k] for k in sorted(c)})
        except Exception as e: print("shape", e)
    txt = (v3 / "notes.chart").read_text()
    import re
    sect = txt.split("[ExpertDrums]")[1].split("}")[0]
    print("   expert ghost N40:", len(re.findall(r"= N 40 ", sect)), "accent N34:", len(re.findall(r"= N 34 ", sect)))
    print((v3 / "song.ini").read_text().split("\n")[:4])
