"""Evaluate the stage (src/chartgen/post_streams.py) on a split: F1 / per-class P,R, hole rates and notes added, before/after.
Usage: streams_eval.py <split> <A|B> [json params override for post_streams.PARAMS]"""
import sys, json, collections
sys.path.insert(0, "experiments/post")
import numpy as np
import streams_lib as L
from streams_data import bundles, ctx_of
from chartgen import post_streams as PS
from chartgen.events import class_counts, micro_f1, prf
from chartgen.labels import Pad
from chartgen.tempo import RES

def holes_of(notes, M=4):
    by = collections.defaultdict(set)
    for n in notes: by[n.tick].add(int(n.pad))
    out = {}
    for pad in PS.CYM_PADS:
        tk = np.array(sorted({n.tick for n in notes if n.pad == pad}))
        holes, nrun, _ = PS.find_holes(tk, RES, M) if len(tk) >= 2 * M else ([], 0, None)
        occ = collections.Counter(PS._occupant_at(by, h.tick, int(pad), max(1.0, 0.03 * h.d)) for h in holes)
        out[pad.name] = (len(holes), nrun, occ)
    return out

def evaluate(bs, stage=PS.apply, M=4):
    cc0 = np.zeros((8, 3), np.int64); cc1 = np.zeros((8, 3), np.int64)
    H0 = collections.defaultdict(lambda: [0, 0, collections.Counter()]); H1 = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    added = []; per_song = []
    for b in bs:
        new = stage(b["notes"], ctx_of(b))
        a = class_counts(L.notes_to_events(b["notes"]), b["ref"]); z = class_counts(L.notes_to_events(new), b["ref"])
        cc0 += a; cc1 += z
        added.append(len(new) - len(b["notes"])); per_song.append((micro_f1(a), micro_f1(z)))
        for H, nn in ((H0, b["notes"]), (H1, new)):
            for k, (nh, nr, occ) in holes_of(nn, M).items():
                H[k][0] += nh; H[k][1] += nr; H[k][2].update(occ)
    return cc0, cc1, H0, H1, added, per_song

def report(which, cc0, cc1, H0, H1, added, n):
    print(f"{which}: songs={n} notes added total={sum(added)} per song mean={np.mean(added):.2f} median={np.median(added):.1f} max={max(added)}")
    print(f"  micro F1 {micro_f1(cc0):.4f} -> {micro_f1(cc1):.4f}")
    for pad in PS.CYM_PADS:
        p0, r0, f0 = prf(*cc0[int(pad)]); p1, r1, f1 = prf(*cc1[int(pad)])
        h0, h1 = H0[pad.name], H1[pad.name]
        print(f"  {pad.name}: P {p0:.3f}->{p1:.3f}  R {r0:.3f}->{r1:.3f}  F1 {f0:.3f}->{f1:.3f} | holes/100 slots {100*h0[0]/max(1,h0[1]+h0[0]):.2f} -> {100*h1[0]/max(1,h1[1]+h1[0]):.2f} "
              f"(n {h0[0]}/{h0[1]+h0[0]} -> {h1[0]}/{h1[1]+h1[0]}) free-slot holes {h0[2]['nothing']+h0[2]['kick']} -> {h1[2]['nothing']+h1[2]['kick']}")

if __name__ == "__main__":
    split, which = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 3: PS.PARAMS.update(json.loads(sys.argv[3]))
    bs = bundles(split, which)
    r = evaluate(bs)
    report(which, *r[:5], len(bs))
