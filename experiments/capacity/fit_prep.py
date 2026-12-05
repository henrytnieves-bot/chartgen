"""Select songs, write selection.json, compute full-mix features for the 20 chart songs (same decoding path as dataset.process_package)."""
import sys, os, json, shutil
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity")
import numpy as np
from fit_common import *
from icache import ICache
from pathlib import Path
from chartgen import audio, config
from chartgen.sng import SngPackage

c = Corpus(); ic = ICache()
pick, skipped = select_chart(c); epick = select_egmd(ic)
sel = {"chart": [{"idx": i, "md5": c.train[i]["md5"], "len": c.train[i]["len"], "name": f'{c.train[i]["artist"]} - {c.train[i]["name"]}'} for i in pick],
       "skipped_chart": skipped,
       "egmd": [{"idx": i, "md5": ic.train[i]["md5"], "len": ic.train[i]["len"], "kit": ic.train[i]["kit"]} for i in epick]}
json.dump(sel, open(SEL, "w"), indent=1)
print(json.dumps(sel, indent=1)[:3000]); print("frames chart", sum(s["len"] for s in sel["chart"]), "egmd", sum(s["len"] for s in sel["egmd"]))
os.makedirs(f"{OUT}/mix_feats", exist_ok=True)
for s in sel["chart"]:
    p = f"{OUT}/mix_feats/{s['md5']}.npy"
    if os.path.exists(p): continue
    work = Path(f"/Volumes/maxone/chartgen/tmp/fit_{s['md5']}")
    shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
    try:
        pkg = SngPackage(f"/Volumes/maxone/chartgen/raw/{s['md5']}.sng")
        names = [n for n in pkg.files if Path(n).suffix.lower() in audio.AUDIO_EXT]
        pkg.extract(work, only=set(names))
        stems = audio.audio_stems(work)
        mix = audio.load_audio(audio.mix_to_wav(stems, work / "mix.wav"))
        f = audio.features(mix.mean(0))
        T = s["len"]
        print(s["md5"], "mix frames", f.shape[0], "cache frames", T, flush=True)
        assert abs(f.shape[0] - T) <= 1, "frame count mismatch"
        if f.shape[0] < T: f = np.pad(f, ((0, T - f.shape[0]), (0, 0)))
        np.save(p, f[:T].astype(np.float16))
    finally:
        shutil.rmtree(work, ignore_errors=True)
