"""Item list for the full STAR Drums training cache ('sep' only). Train mixes = STAR 'training' split with an annotation on disk.
Dev = fixed 3% of songs by md5(song id) (STAR ships validation annotations but no validation mixes on disk, so a hash split is used).
STAR's own validation/test splits are never included."""
import hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import icache_items as I

OUT = I.ROOT + "/sfull"
PILOT = I.OUT + "/feats/sep"


def is_dev(seq):
    return int(hashlib.md5(("sfull:" + seq).encode()).hexdigest()[:8], 16) % 100 < 3


def items():
    m = json.load(open(I.STAR + "/manifest.json")); ok = {k for k, v in m.items() if v.get("ok")}
    out = []
    for k in sorted(ok):
        p = k.split("/")
        if m[k]["kind"] != "mix" or len(p) < 4 or p[2] != "training":
            continue
        stem = os.path.splitext(p[-1])[0]
        ann = k.replace("/audio/mix/", "/annotation/").rsplit(".", 1)[0] + ".txt"
        if ann not in ok:
            continue
        seq, kit = stem.split("_mix_")
        out.append(dict(id="star_" + stem, source="star", split="dev" if is_dev(seq) else "train", kit=kit, seq=seq,
                        collection=p[3], audio=I.STAR + "/" + k, ann=I.STAR + "/" + ann))
    return out
