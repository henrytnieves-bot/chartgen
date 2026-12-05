"""Build onset-conditioned windows (frames [-10,+74) around a hit; the model crops [-8,+72), +-2 frame jitter in training).
Outputs /Volumes/maxone/chartgen/instruments/osc/{ic,real}_{cym,tom}_*.  float16 windows [N,84,84].
Classes: cym 0=hihat(closed+open) 1=ride(incl bell) 2=crash family(crash,china,splash); tom 0=high 1=low(mid+floor).
ICache: per (source,cond,split,class) random subsample cap (train 3000, dev 2500); the track context (mean window of ALL
hits of the family in the song, before subsampling) is computed from every hit.  Reads features with pread (no mmap residency).
"""
import sys, pickle, collections
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from icache import ICache
import mdb, enst
OUT = "/Volumes/maxone/chartgen/instruments/osc/"
PRE, POST = 10, 74
CYM = {**{k: 0 for k in ("hh_closed", "hh_open", "CHH", "OHH")}, **{k: 1 for k in ("ride_bell", "ride_bow", "ride_edge", "RD", "RB")},
       **{k: 2 for k in ("china", "crash", "splash_edge_crash", "CRC", "CHC", "SPC")}}
TOM = {"tom_high": 0, "HT": 0, "tom_mid": 1, "tom_floor": 1, "MT": 1, "LT": 1}
CAP = {"train": 3000, "dev": 2500}

def win(F, t):
    """F [T,84] f32/f16, frame t -> [84,84] window rows t-PRE..t+POST, zero padded."""
    T = len(F); w = np.zeros((PRE + POST, 84), np.float32); a, b = t - PRE, t + POST
    lo, hi = max(a, 0), min(b, T)
    if hi > lo: w[lo - a:hi - a] = F[lo:hi]
    return w

def build_ic():
    ic = ICache(mmap=True); off = ic.feats.offset
    rng = np.random.default_rng(0)
    # decide hits per song
    out = {fam: {"X": [], "y": [], "song": [], "source": [], "cond": [], "split": [], "kit": []} for fam in ("cym", "tom")}
    ctx = {fam: [] for fam in out}; ctxid = {fam: {} for fam in out}
    # per group subsample plan: collect (song idx, hit idx, class) lists
    plan = {}
    for fam, mp in (("cym", CYM), ("tom", TOM)):
        grp = collections.defaultdict(list)
        for si, s in enumerate(ic.songs):
            for hi, f in enumerate(s["fine"]):
                if f in mp: grp[(s["source"], s["cond"], s["split"], mp[f])].append((si, hi))
        keep = collections.defaultdict(set)
        for k, v in grp.items():
            n = len(v); cap = CAP[k[2]]
            sel = rng.choice(n, cap, replace=False) if n > cap else np.arange(n)
            print(fam, k, "hits", n, "kept", len(sel), flush=True)
            for j in sel: keep[v[j][0]].add((v[j][1], k[3]))
        plan[fam] = keep
    with open(ic.feats.filename, "rb") as fh:
        for si, s in enumerate(ic.songs):
            F = np.fromfile(fh, np.float16, s["len"] * 84, off + s["start"] * 84 * 2).reshape(-1, 84).astype(np.float32) if False else None
            fh.seek(off + s["start"] * 84 * 2)
            F = np.frombuffer(fh.read(s["len"] * 84 * 2), np.float16).reshape(-1, 84)
            tt = np.asarray(s["expert_times"], float)
            for fam, mp in (("cym", CYM), ("tom", TOM)):
                allh = [hi for hi, f in enumerate(s["fine"]) if f in mp]
                if not allh: continue
                acc = np.zeros((PRE + POST, 84), np.float64)
                for hi in allh: acc += win(F, int(round(tt[hi] * 100)))
                ctxid[fam][si] = len(ctx[fam]); ctx[fam].append((acc / len(allh)).astype(np.float16))
                for hi, c in sorted(plan[fam].get(si, ())):
                    o = out[fam]; o["X"].append(win(F, int(round(tt[hi] * 100))).astype(np.float16)); o["y"].append(c); o["song"].append(ctxid[fam][si])
                    o["source"].append(s["source"]); o["cond"].append(s["cond"]); o["split"].append(s["split"]); o["kit"].append(s["kit"])
            if si % 300 == 0: print("song", si, flush=True)
    for fam in out:
        o = out[fam]; np.save(OUT + f"ic_{fam}_X.npy", np.stack(o.pop("X")))
        np.save(OUT + f"ic_{fam}_ctx.npy", np.stack(ctx[fam]))
        np.savez(OUT + f"ic_{fam}_meta.npz", **{k: np.array(v) for k, v in o.items()})
        print(fam, "windows", len(o["y"]), flush=True)

def real_labels(bench, lab):
    lab = str(lab)
    cl = (enst.REQ if bench == "enst" else mdb.REQ).get(lab)
    c = {"hihat": ("cym", 0), "ride": ("cym", 1), "crash": ("cym", 2), "high_tom": ("tom", 0), "low_tom": ("tom", 1)}.get(cl)
    return c

def build_real():
    out = {fam: {"X": [], "y": [], "track": [], "bench": [], "drummer": [], "real": [], "time": []} for fam in ("cym", "tom")}
    ctx = {fam: [] for fam in out}
    names = {"cym": [], "tom": []}
    for bench, trs in (("mdb", mdb.tracks("sep")), ("enst", enst.tracks("sep"))):
        for tr in trs:
            F = tr.feats
            for fam in ("cym", "tom"):
                hs = []
                for t, l in zip(tr.times, tr.labels):
                    if l == "c4#ride": continue
                    c = real_labels(bench, l)
                    if c and c[0] == fam: hs.append((float(t), c[1]))
                if not hs: continue
                ws = [win(F, int(round(t * 100))) for t, _ in hs]
                tid = len(ctx[fam]); ctx[fam].append(np.mean(ws, 0).astype(np.float16)); names[fam].append(f"{bench}/{tr.name}")
                o = out[fam]
                for (t, c), w in zip(hs, ws):
                    o["X"].append(w.astype(np.float16)); o["y"].append(c); o["track"].append(tid); o["bench"].append(bench)
                    o["drummer"].append(getattr(tr, "drummer", 0)); o["real"].append(bench == "enst" and "_MIDI-" not in tr.name); o["time"].append(t)
    for fam in out:
        o = out[fam]; np.save(OUT + f"real_{fam}_X.npy", np.stack(o.pop("X")))
        np.save(OUT + f"real_{fam}_ctx.npy", np.stack(ctx[fam]))
        np.savez(OUT + f"real_{fam}_meta.npz", names=np.array(names[fam]), **{k: np.array(v) for k, v in o.items()})
        print(fam, "real windows", len(o["y"]), dict(collections.Counter(zip(o["bench"], o["y"]))), flush=True)

if __name__ == "__main__":
    which = sys.argv[1]
    build_ic() if which == "ic" else build_real()
