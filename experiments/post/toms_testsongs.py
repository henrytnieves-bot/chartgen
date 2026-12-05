"""post_toms on the user's three test songs (saved features/probabilities; beats from the audio via Beat This as chart_song does). Not tuned on."""
import sys, json, collections, numpy as np
import toms_lib as L
from pathlib import Path
from chartgen import audio, config, infer, post_toms as PT
from chartgen.events import decode
from chartgen.tempo import build_grid, quantize, track_beats
from chartgen.post import Ctx
from chartgen.labels import Pad
import torch
SONGS = {"Hook": ("Blues_Traveler_-_Hoo", "test_charts/Blues Traveler - Hook.mp3"),
         "Evangelion": ("The_Cruel_Angel's_Th", "test_charts/The Cruel Angel's Thesis Evangelion Finally.mp3"),
         "Bosstones": ("The_Mighty_Mighty_Bo", "test_charts/The Mighty Mighty Bosstones - The Impression That I Get (Official Music Video).mp3")}
CK = {"A": L.SL.CK["A"], "B": L.SL.CK["B"]}
res = {}
for name, (stem, mp3) in SONGS.items():
    d = np.load(f"/Volumes/maxone/chartgen/post/testsongs/{stem}.npz")
    mix = audio.load_audio(Path(mp3)); beats, downbeats = track_beats(mix)
    end = mix.shape[1] / config.SAMPLE_RATE; grid = build_grid(beats, downbeats, end); del mix
    for key in "BA":
        P = d["P" + key].astype(np.float32); th = L.SL.thresholds(key)
        ev = decode(P, th); ticks = quantize(ev.times, ev.pads, grid)
        ctx = Ctx(probs=P, feats=d["feats"].astype(np.float32), drums_mono=np.zeros(1, np.float32), grid=grid, thresholds=th)
        notes = infer.model_pnotes(ev, ticks, ctx)
        out = {}
        for cfg, st in (("pipe_no_toms", ("snare", "streams", "play")), ("pipe_toms", ("snare", "toms", "streams", "play"))):
            o = infer.postprocess(list(notes), ctx, st, log=lambda *_: None)[0]
            by = collections.Counter(n.tick for n in o if int(n.pad) in L.TOMS); tn = sum(by.values()); sk = sum(v for v in by.values() if v >= 2)
            lanes = collections.Counter("YBG"[L.LANE[int(n.pad)]] for n in o if int(n.pad) in L.TOMS)
            out[cfg] = dict(tom_notes=tn, tom_hits=len(by), stacked_notes=sk, stacked_hits=sum(v >= 2 for v in by.values()), share=round(sk / max(tn, 1), 3), lanes=dict(lanes), notes=len(o))
        res[f"{name}_{key}"] = out
        print(name, key, json.dumps(out), flush=True)
json.dump(res, open(L.OUT / "testsongs.json", "w"), indent=1)
