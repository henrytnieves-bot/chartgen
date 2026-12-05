"""v3 vs v4 test charts: parse, stacked toms, Hook crash bins 4:00-4:45, dynamics modifier orphans, concrete diffs."""
import re, glob, collections, sys
from pathlib import Path
sys.path.insert(0, "src")
from chartgen.charts import parse_dot_chart
SONGS = ["Blues Traveler - Hook", "Evangelion Finally - A Cruel Angel's Thesis", "The Mighty Mighty Bosstones - The Impression That I Get"]
def body(txt, sec):
    m = re.search(r"\[%s\]\s*\{(.*?)\}" % sec, txt, re.S); return m.group(1) if m else ""
def tempo_map(txt):
    res = int(re.search(r"Resolution = (\d+)", txt)[1]); bs = [(int(a), int(b)) for a, b in re.findall(r"(\d+) = B (\d+)", body(txt, "SyncTrack"))]
    return res, sorted(bs)
def t_of(tick, res, bs):
    t = 0.0; last = 0; bpm = bs[0][1]
    for tk, b in bs:
        if tk >= tick: break
        t += (tk - last) / res * 60000000 / bpm; last = tk; bpm = b
    return t + (tick - last) / res * 60000000 / bpm
PN = {(0, 0): "KICK", (1, 0): "SNARE"}
def pads(ns):
    out = set()
    for n in ns:
        if n == 0: out.add("KICK")
        if n == 1: out.add("SNARE")
        if n == 2: out.add("Y_CYM" if 66 in ns else "Y_TOM")
        if n == 3: out.add("B_CYM" if 67 in ns else "B_TOM")
        if n == 4: out.add("G_CYM" if 68 in ns else "G_TOM")
    return out
def load(d):
    txt = open(d + "/notes.chart", encoding="utf-8").read(); res, bs = tempo_map(txt); by = collections.defaultdict(set)
    for m in re.finditer(r"(\d+) = N (\d+) (\d+)", body(txt, "ExpertDrums")): by[int(m[1])].add(int(m[2]))
    return txt, res, bs, by
def orphans(by):
    bad = 0; c = 0
    for t, s in by.items():
        for n in s:
            if 34 <= n <= 38 or 40 <= n <= 44:
                c += 1; lane = n - 33 if n <= 38 else n - 39
                if lane not in s: bad += 1
    return c, bad
TOMS = {"Y_TOM", "B_TOM", "G_TOM"}
def mmss(t): return f"{int(t//60)}:{t%60:05.2f}"
for song in SONGS:
    d3 = f"test_charts/out/{song} (chartgen v3)"; d4 = f"test_charts/out/{song} (chartgen v4)"
    r = {}
    for k, d in (("v3", d3), ("v4", d4)):
        txt, res, bs, by = load(d); P = {t: pads(s) for t, s in by.items()}
        parsed = {dif: parse_dot_chart(Path(d + "/notes.chart"), dif) for dif in ("easy", "medium", "hard", "expert")}
        tomh = [t for t, p in P.items() if p & TOMS]; st = [t for t in tomh if len(P[t] & TOMS) >= 2]
        cnt = collections.Counter(x for p in P.values() for x in p)
        r[k] = dict(P=P, res=res, bs=bs, parse={a: (None if b is None else len(b.times)) for a, b in parsed.items()}, tom_hits=len(tomh), stacked=len(st),
                    stacked_notes=sum(len(P[t] & TOMS) for t in st), cnt=cnt, orph=orphans(by), n=sum(len(p) for p in P.values()))
    print("=====", song); 
    for k in ("v3", "v4"):
        x = r[k]; print(k, "parse(expert..)", x["parse"], "notes", x["n"], "tom hits", x["tom_hits"], "stacked hits", x["stacked"], "stacked notes", x["stacked_notes"], "dyn mods/orphans", x["orph"], dict(x["cnt"]))
    # diff by (tick,pad); NB v3 and v4 share the same tempo map if beats tracked identically
    same_tm = r["v3"]["bs"] == r["v4"]["bs"]; print("same tempo map", same_tm)
    P3, P4 = r["v3"]["P"], r["v4"]["P"]; res, bs = r["v4"]["res"], r["v4"]["bs"]
    add = [(t, p) for t in P4 for p in P4[t] - P3.get(t, set())]; rem = [(t, p) for t in P3 for p in P3[t] - P4.get(t, set())]
    print("added", collections.Counter(p for _, p in add), "removed", collections.Counter(p for _, p in rem))
    if song.startswith("Blues"):
        for k in ("v3", "v4"):
            c = collections.Counter(int(t_of(t, r[k]["res"], r[k]["bs"]) / 1000 // 15) for t, p in r[k]["P"].items() if "G_CYM" in p)
            print(k, "crash per 15s bins 0..18", [c.get(i, 0) for i in range(19)], "| 4:00-4:45 total", sum(c.get(i, 0) for i in (16, 17, 18)))
    un = [(t, P3[t], P4.get(t, set())) for t in P3 if len(P3[t] & TOMS) >= 2 and len(P4.get(t, set()) & TOMS) < 2]
    print("un-stack examples", len(un))
    for t, a, b in un[:5]: print("  ", mmss(t_of(t, res, bs) / 1000), "v3", sorted(a), "-> v4", sorted(b))
    ac = [(t, P4[t]) for t in P4 if "G_CYM" in P4[t] and "G_CYM" not in P3.get(t, set())]
    print("added-crash examples", len(ac))
    for t, b in ac[:6]: print("  ", mmss(t_of(t, res, bs) / 1000), "v3", sorted(P3.get(t, set())), "-> v4", sorted(b))
    # damage checks: hands>2, lane clashes, ride+crash same tick, empty-hit v4 but not v3
    dmg = collections.Counter()
    for t, p in P4.items():
        if len(p - {"KICK"}) > 2: dmg["hands>2"] += 1
        if "B_CYM" in p and "G_CYM" in p: dmg["ride+crash"] += 1
        if "B_TOM" in p and "B_CYM" in p: dmg["blue lane clash"] += 1
        if "G_TOM" in p and "G_CYM" in p: dmg["green lane clash"] += 1
        if "Y_TOM" in p and "Y_CYM" in p: dmg["yellow lane clash"] += 1
    gone = [t for t in P3 if t not in P4]; dmg["hits_fully_removed"] = len(gone)
    print("damage", dict(dmg), "removed-hit kinds", collections.Counter(tuple(sorted(P3[t])) for t in gone).most_common(5))

# ---- Hook added-note listing
song = SONGS[0]
_, res, bs, by3 = load(f"test_charts/out/{song} (chartgen v3)"); _, _, _, by4 = load(f"test_charts/out/{song} (chartgen v4)")
P3 = {t: pads(s) for t, s in by3.items()}; P4 = {t: pads(s) for t, s in by4.items()}
ad = sorted((t, p) for t in P4 for p in P4[t] - P3.get(t, set()))
print("HOOK added notes:", [(mmss(t_of(t, res, bs) / 1000), p) for t, p in ad])
g = sorted(t_of(t, res, bs) / 1000 for t, p in P4.items() if "G_CYM" in p and t_of(t, res, bs) / 1000 > 270)
print("HOOK v4 crash times >4:30:", [round(x, 2) for x in g]); print("gaps ms", [round((b - a) * 1000) for a, b in zip(g, g[1:])])
ky = sorted(t_of(t, res, bs) / 1000 for t, p in P4.items() if "Y_CYM" in p and 270 < t_of(t, res, bs) / 1000 < 290)
print("hook Y_CYM 4:30-4:50 count", len(ky), "last Y_CYM", ky[-3:] if ky else None)
print("hook hits 4:38-4:46 v4:", [(mmss(t_of(t, res, bs) / 1000), sorted(p)) for t, p in sorted(P4.items()) if 278 < t_of(t, res, bs) / 1000 < 286][:60])
