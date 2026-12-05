"""Report from stats pickle: PR vs threshold, best per-class threshold, offsets, strengths."""
import pickle, sys, numpy as np
d = pickle.load(open(sys.argv[1], "rb")); R, rc = d["R"], d["refcount"]
TH = dict(zip("BD SD TT HH CY".split(), [0.22, 0.24, 0.32, 0.22, 0.30]))
for k in "BD SD TT HH CY".split():
    proc, tp, off, raw = R[f"{k}_proc"], R[f"{k}_tp"], R[f"{k}_off"], R[f"{k}_raw"]
    nref = rc[k]; print(f"== {k} nref {nref}  candidates@0.04 {len(proc)}  max recall {tp.sum()/nref:.3f}")
    best = (0, 0)
    for th in [0.04, 0.06, .1, .15, .2, .22, .24, .3, .32, .4, .5, .6, .7]:
        m = proc >= th; n = m.sum(); t = tp[m].sum(); p = t / max(n, 1); r = t / nref; f = 2 * p * r / (p + r + 1e-9)
        print(f"  th {th:.2f} n {n:8d} P {p:.3f} R {r:.3f} F {f:.3f}", "<-- default" if abs(th - TH[k]) < 1e-6 else "")
    ths = np.arange(.04, .8, .01); fs = []
    for th in ths:
        m = proc >= th; t = tp[m].sum(); n = m.sum(); p = t / max(n, 1); r = t / nref; fs.append(2 * p * r / (p + r + 1e-9))
    print(f"  best det-F1 {max(fs):.3f} at th {ths[int(np.argmax(fs))]:.2f}")
    m = proc >= TH[k]; o = off[m & tp] * 1000
    print(f"  TP offset ms (est-ref) mean {o.mean():+.1f} median {np.median(o):+.1f} std {o.std():.1f} p10 {np.percentile(o,10):+.0f} p90 {np.percentile(o,90):+.0f}; frac |o|>30ms {np.mean(np.abs(o)>30):.3f}")
    for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)]:
        mm = (raw >= lo) & (raw < hi) & (proc >= TH[k]); print(f"   raw act {lo:.1f}-{hi:.1f}: n {mm.sum():7d} precision {tp[mm].mean() if mm.sum() else 0:.3f}")
    # timing shift gain: fraction matched if we shift by delta (approx via off distribution among nearest ref)
    ofa = off[m] * 1000
    for sh in [-20, -10, -5, 0, 5, 10, 20]:
        print(f"   shift {sh:+d}ms: matched frac of dets {np.mean(np.abs(ofa - sh) <= 50):.4f}", end=";")
    print()
print(d["KICK"]); print(d["MISS"])
for k, v in d["RAT"].items(): print(k, len(v), np.percentile(v, [10, 50, 90]))
