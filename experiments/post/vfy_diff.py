"""Before/after (--no-post vs full pipeline) Expert diff of two notes.chart files. usage: vfy_diff.py before.chart after.chart"""
import re, sys, collections

NAMES = {0: "kick", 1: "snare", 2: "Y", 3: "B", 4: "G(4)", 5: "G(5)"}


def parse(path):
    txt = open(path, encoding="utf-8").read()
    res = int(re.search(r"Resolution = (\d+)", txt)[1])
    tempo = sorted((int(a), int(b) / 1000) for a, b in re.findall(r"(\d+) = B (\d+)", txt))
    ts = sorted((int(a), int(b)) for a, b in re.findall(r"(\d+) = TS (\d+)", txt))
    body = re.search(r"\[ExpertDrums\]\s*\{(.*?)\}", txt, re.S)[1]
    by = collections.defaultdict(set)
    for a, n in re.findall(r"(\d+) = N (\d+) 0", body):
        by[int(a)].add(int(n))
    return res, tempo, ts, by


def tsec(tick, res, tempo):
    t = 0.0; last = 0; bpm = tempo[0][1]
    for tk, b in tempo:
        if tk >= tick: break
        t += (tk - last) / res * 60 / bpm; last = tk; bpm = b
    return t + (tick - last) / res * 60 / bpm


def label(s):
    out = []
    for n in sorted(s):
        if n <= 5:
            nm = NAMES[n]
            if n in (2, 3, 4) and (64 + n) in s: nm += "cym"
            elif n in (2, 3, 4): nm += "tom"
            out.append(nm)
        elif n in (40, 41, 42, 43, 44): out.append("GHOST")
    return "+".join(out)


def core(s):
    return {n for n in s if n <= 5}


if __name__ == "__main__":
    res, tempo, ts, A = parse(sys.argv[1]); _, _, _, B = parse(sys.argv[2])
    ghost = [t for t, s in B.items() if 40 in s]
    dropped_snare = [t for t in A if 1 in A[t] and 1 not in B.get(t, set())]
    added = [(t, n) for t in B for n in core(B[t]) - core(A.get(t, set()))]
    removed = [(t, n) for t in A for n in core(A[t]) - core(B.get(t, set())) if n != 1]
    print("ghost", len(ghost), "dropped snares", len(dropped_snare), "added lane-notes", len(added), "removed non-snare lane-notes", len(removed))
    print("snares before", sum(1 for s in A.values() if 1 in s), "after", sum(1 for s in B.values() if 1 in s))
    beat = lambda t: t / res

    def ctx(t, S):
        near = [(x, S[x]) for x in sorted(S) if abs(x - t) <= res * 1.0]
        return " ".join(f"{(x-t)/res:+.2f}:{label(s)}" for x, s in near)
    def show(title, items, S_before, S_after, k=6):
        print(f"\n== {title}")
        for t in items[:: max(1, len(items) // k)][:k]:
            print(f"t={tsec(t,res,tempo):7.2f}s beat={beat(t):.2f}")
            print("   before:", ctx(t, S_before)); print("   after :", ctx(t, S_after))
    show("ghost-marked snare", ghost, A, B)
    show("dropped snare", dropped_snare, A, B, 8)
    show("added note", [t for t, n in added], A, B)
    show("removed non-snare note", [t for t, n in removed], A, B, 8)
    # context of dropped snares: nearest other snare (sec)
    sn = sorted(tsec(t, res, tempo) for t in B if 1 in B[t])
    import bisect
    gaps = []
    for t in dropped_snare:
        x = tsec(t, res, tempo); i = bisect.bisect(sn, x)
        gaps.append(min([abs(x - sn[j]) for j in (i - 1, i) if 0 <= j < len(sn)] or [99]))
    if gaps:
        import statistics
        print("\ndropped snare: median distance to nearest surviving snare %.2fs; %d of %d have a surviving snare within 0.6s" % (statistics.median(gaps), sum(g < 0.6 for g in gaps), len(gaps)))
