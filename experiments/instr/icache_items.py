"""Item lists for the instrument-labelled cache (STAR from manifest.json 'ok' entries; E-GMD pilot).
Item dict: id, source ('star'|'egmd'), split ('train'|'dev'), kit, seq (sequence/song id), audio (path), drums (path|None, STAR resynth stem),
ann (path), dur (s, E-GMD only)."""
import csv, json, os, re, hashlib
import numpy as np

ROOT = "/Volumes/maxone/chartgen/instruments"
STAR = ROOT + "/star"
EG = ROOT + "/egmd"
OUT = ROOT + "/icache"
SEED = 0


def star_items():
    m = json.load(open(STAR + "/manifest.json"))
    ok = {k for k, v in m.items() if v.get("ok")}
    items = []
    for k in sorted(ok):
        if m[k]["kind"] != "mix":
            continue
        parts = k.split("/")
        split = "dev" if parts[2] == "test" else "train"
        if parts[2] == "validation":
            continue
        stem = os.path.splitext(parts[-1])[0]
        ann = k.replace("/audio/mix/", "/annotation/").rsplit(".", 1)[0] + ".txt"
        if ann not in ok:
            continue
        dr = k.replace("/audio/mix/", "/audio/re_synthesized_drum/").replace("_mix_", "_re_synth_drum_", 1)
        # song id = text before "_mix_" (kit-independent)
        seq = stem.split("_mix_")[0]
        kit = stem.split("_mix_")[1]
        items.append(dict(id="star_" + stem, source="star", split=split, kit=kit, seq=seq,
                          audio=STAR + "/" + k, drums=(STAR + "/" + dr) if dr in ok else None, ann=STAR + "/" + ann))
    return items


def egmd_items():
    pl = json.load(open(EG + "/pilot_list.json"))
    rows = {r["audio_filename"]: r for r in csv.DictReader(open(EG + "/e-gmd-v1.0.0.csv"))}
    items = []
    for kit, files in pl["kits"].items():
        for f in files:
            if not f.endswith(".wav"):
                continue
            r = rows[f]
            sp = "train" if r["split"] == "train" else "dev"
            items.append(dict(id="egmd_" + f[:-4].replace("/", "__"), source="egmd", split=sp, kit=kit, seq=r["id"],
                              egsplit=r["split"], audio=EG + "/files/" + f, drums=None, ann=EG + "/files/" + f[:-4] + ".midi",
                              dur=float(r["duration"])))
    return items


def egmd_sep_subset(items, frac=0.5):
    """About `frac` of the hours of every (kit, split) group, chosen by a fixed-seed shuffle."""
    rng = np.random.default_rng(SEED)
    out = set()
    groups = {}
    for it in items:
        groups.setdefault((it["kit"], it["egsplit"]), []).append(it)
    for key in sorted(groups):
        g = sorted(groups[key], key=lambda i: i["id"])
        rng.shuffle(g)
        tot = sum(i["dur"] for i in g); acc = 0.0
        for i in g:
            if acc >= frac * tot:
                break
            out.add(i["id"]); acc += i["dur"]
    return out


def rng_for(item_id, salt=""):
    h = int(hashlib.md5((item_id + salt + str(SEED)).encode()).hexdigest()[:8], 16)
    return np.random.default_rng(h)
