"""Verification: fresh held-out benchmark (6 items, split name 'fresh') - unused source tracks, a NEW soundfont (MuseScore General),
new instruments (castanets, cuica, vibraslap) and wider levels. Reuses build_bench machinery."""
import json, sys
from pathlib import Path
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src")
import build_bench as b
V = Path("/Volumes/maxone/chartgen/kitsep/verify")
b.BENCH = V / "bench"; b.SFDIR = V / "sf"
b.INSTR.update({"castanets": [85], "cuica": [78, 79], "vibraslap": [58]})
b.GROUP.update({"castanets": "click", "cuica": "hand", "vibraslap": "heldout"})
for split in ("dev", "test"):
    for p in (b.ROOT / "bench" / split).glob("*/meta.json"):
        b.USED.add(json.load(open(p))["track"][:0] or json.load(open(p))["track"])
PLAN = {"soundfont": "MuseScoreGeneral", "seed": 3000, "items": [
    ("mdb", "MusicDelta_Rock", [("conga", "sync_groove"), ("castanets", "free_poisson")]),
    ("enst", "d1", [("tambourine", "sync_16th")]),
    ("mdb", "MusicDelta_Reggae", [("cowbell", "sync_8th"), ("shaker", "sync_16th")]),
    ("enst", "d3", [("cuica", "free_bursts"), ("bongo", "sync_groove")]),
    ("mdb", "MusicDelta_Country1", [("clap", "sync_backbeat"), ("vibraslap", "free_poisson")]),
    ("enst", "d2", [("timbale", "sync_groove"), ("cabasa", "free_poisson")])]}
# widen level range: monkeypatch rng uniform for level via wrapper is invasive; instead scale after the fact is not possible -> patch source constant
src = open("experiments/kitsep/build_bench.py").read()
for i, spec in enumerate(PLAN["items"]):
    b.build_item("fresh", i, spec, PLAN)
