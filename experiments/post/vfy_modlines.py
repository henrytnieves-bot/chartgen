"""Verify: every dynamics modifier line (34-38 accent, 40-44 ghost) sits on a tick with the matching lane note; also corpus check of the same convention."""
import sys, re, glob, collections


def scan(txt):
    out = {}
    for name, body in re.findall(r"\[(\w+)\]\s*\{(.*?)\}", txt, re.S):
        if not name.endswith("Drums"):
            continue
        by = collections.defaultdict(set)
        for m in re.finditer(r"(\d+) = N (\d+) (\d+)", body):
            by[int(m[1])].add(int(m[2]))
        c = collections.Counter(); bad = 0
        for t, s in by.items():
            for n in s:
                if 34 <= n <= 38 or 40 <= n <= 44:
                    c[n] += 1
                    lane = n - 33 if n <= 38 else n - 39
                    if lane not in s:
                        bad += 1
        out[name] = (dict(c), bad, len(by))
    return out


if __name__ == "__main__":
    for d in sorted(glob.glob("test_charts/out/*chartgen v3*")):
        txt = open(d + "/notes.chart", encoding="utf-8").read()
        for name, r in scan(txt).items():
            print(d.split("/")[-1][:35], name, r)
    # corpus: pass .chart files as args
    tot = collections.Counter()
    for f in sys.argv[1:]:
        try:
            txt = open(f, encoding="utf-8-sig", errors="replace").read()
        except Exception:
            continue
        for name, (c, bad, n) in scan(txt).items():
            if name == "ExpertDrums":
                for k, v in c.items():
                    tot[k] += v
                tot["orphan"] += bad
    if tot:
        print("corpus", dict(tot))
