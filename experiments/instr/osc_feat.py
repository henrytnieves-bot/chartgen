"""Experiment 5: mean log-spectrum over time (attack 0-5 / sustain 5-30 / tail 30-72 frames after the hit) of crash / ride / open hat /
closed hat in ICache dev (sep; E-GMD and STAR separately) vs ENST sep (all 64 tracks) and MDB sep, as 6 band groups of 14 bands (low->high).
Values: mean of the 84-band log features the model sees, minus nothing (absolute), per-class mean over all hits (up to 2500 random per class)."""
import sys, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np
from icache import ICache
import mdb, enst
from osc_data import win, OUT
rng = np.random.default_rng(0)
MAP_IC = {**{k: "closed_hat" for k in ("hh_closed", "CHH")}, **{k: "open_hat" for k in ("hh_open", "OHH")},
          **{k: "ride" for k in ("ride_bell", "ride_bow", "ride_edge", "RD", "RB")}, **{k: "crash" for k in ("china", "crash", "splash_edge_crash", "CRC", "CHC", "SPC")}}
MAP_ENST = {"chh": "closed_hat", "ohh": "open_hat", "rc2": "ride", "rc3": "ride", "rc4": "ride", **{k: "crash" for k in ("c1", "cr1", "cr2", "cr5", "ch1", "ch5", "spl2")}}
MAP_MDB = {"CHH": "closed_hat", "OHH": "open_hat", "RDC": "ride", "RDB": "ride", "CRC": "crash", "CHC": "crash", "SPC": "crash"}
acc = {}   # (dataset, cls) -> list of (song/track key, hit time)
def add(ds, cls, item): acc.setdefault((ds, cls), []).append(item)
ic = ICache(mmap=True); off = ic.feats.offset
songs = [s for s in ic.songs if s["split"] == "dev" and s["cond"] == "sep"]
for s in songs:
    for t, f in zip(s["expert_times"], s["fine"]):
        if f in MAP_IC: add("icdev_" + s["source"], MAP_IC[f], (("ic", s["md5"]), float(t)))
enst_tr = {t.name: t for t in enst.tracks("sep")}; mdb_tr = {t.name: t for t in mdb.tracks("sep")}
for ds, trs, mp in (("enst", enst_tr, MAP_ENST), ("mdb", mdb_tr, MAP_MDB)):
    for n, t in trs.items():
        for tt, l in zip(t.times, t.labels):
            if str(l) in mp: add(ds, mp[str(l)], ((ds, n), float(tt)))
sums = {}; cnt = {}
sel = {}
for k, v in acc.items():
    idx = rng.choice(len(v), min(2500, len(v)), replace=False); sel[k] = [v[i] for i in sorted(idx)]
    print(k, "hits", len(v), "used", len(sel[k]), flush=True)
need = {}
for k, v in sel.items():
    for (src, key), t in v: need.setdefault((src, key), []).append((k, t))
songd = {s["md5"]: s for s in songs}
with open(ic.feats.filename, "rb") as fh:
    for (src, key), items in need.items():
        if src == "ic":
            s = songd[key]; fh.seek(off + s["start"] * 84 * 2); F = np.frombuffer(fh.read(s["len"] * 84 * 2), np.float16).reshape(-1, 84).astype(np.float32)
        else: F = (enst_tr if src == "enst" else mdb_tr)[key].feats
        for k, t in items:
            w = win(F, int(round(t * 100)))[2:82]
            sums[k] = sums.get(k, 0) + w; cnt[k] = cnt.get(k, 0) + 1
res = {}
print("mean log feature per band group (14 bands each, low->high); spans: attack(0-5) sustain(5-30) tail(30-72)")
for k in sorted(sums):
    w = sums[k] / cnt[k]
    row = {}
    for nm, (a, b) in (("attack", (8, 13)), ("sustain", (13, 38)), ("tail", (38, 80))):
        row[nm] = w[a:b].reshape(-1, 84).mean(0).reshape(6, 14).mean(1).round(3).tolist()
    sus = np.array(row["sustain"]); tail = np.array(row["tail"]); att = np.array(row["attack"])
    row["n"] = cnt[k]; row["tail_minus_attack_mean"] = round(float((tail - att).mean()), 3); row["sustain_minus_attack_mean"] = round(float((sus - att).mean()), 3)
    row["tilt_high_minus_low_sustain"] = round(float(sus[3:].mean() - sus[:3].mean()), 3)
    res["/".join(k)] = row
    print(f"{k[0]:12s} {k[1]:11s} n={cnt[k]:5d} att {row['attack']} sus {row['sustain']} tail {row['tail']} tail-att {row['tail_minus_attack_mean']:.2f} tilt {row['tilt_high_minus_low_sustain']:.2f}")
json.dump(res, open(OUT + "feat_table.json", "w"), indent=1)
