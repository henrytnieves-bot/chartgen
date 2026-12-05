"""Hook v6: the standard chart_song pipeline (beat grid, quantise, post stages incl. crashrun, difficulties, audio) but with
(a) the BS-Roformer-SW drum stem made on a GPU cluster instead of htdemucs and (b) the 4x w4_widen model with 8-pad thresholds tuned on tune60.
Backing track = mix - drum stem.   .venv/bin/python experiments/aws/full/make_v6.py [--ghost_half --ver v7]
--ghost_half (user preference for Hook, 2026-12-05: "too many snare ghost notes ... cut the number in half"): of the snares post_snare marks
GHOST, the less confident half (model p below the median p of the ghosts) is dropped; normal snares are untouched. Default PARAMS unchanged."""
import sys, json
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/capacity"); sys.path.insert(0, "src")
from pathlib import Path
import numpy as np, torch, librosa
from common import gpu_slot
from chartgen import audio, config, infer
import chartgen.model as CM
from size_common import build
MP3 = Path("test_charts/Blues Traveler - Hook.mp3"); STEM = "/Volumes/maxone/chartgen/post/testsongs/sep/stems/rof_sw_drums.wav"
CK = str(__import__("pathlib").Path(__file__).resolve().parents[3] / "models/w4_widen.pt")
TH = json.load(open(__import__("pathlib").Path(__file__).resolve().parents[3] / "models/w4_thresholds.json"))["thresholds_native8_tune60"]
def separate(mix, *a, **k):
    d, sr = librosa.load(STEM, sr=config.SAMPLE_RATE, mono=False); d = d.astype(np.float32)
    n = mix.shape[1]; d = d[:, :n] if d.shape[1] >= n else np.pad(d, ((0, 0), (0, n - d.shape[1])))
    print(f"using BS-Roformer-SW drum stem {d.shape}; mix {mix.shape}")
    return {"drums": d, "backing": (mix - d).astype(np.float32)}
def load(name, device="cpu"):
    ck = torch.load(CK, map_location="cpu", weights_only=False); m = build(float(ck["w"]), False); m.load_state_dict(ck["state_dict"])
    ck["thresholds"] = np.asarray(TH, np.float32); print("model w4_widen, thresholds", np.round(TH, 2).tolist()); return m.to(device), ck
audio.separate = separate; CM.load = load
import argparse; ap = argparse.ArgumentParser(); ap.add_argument("--ghost_half", action="store_true"); ap.add_argument("--ver", default="v6")
ap.add_argument("--mp3", default=str(MP3)); ap.add_argument("--stem", default=STEM); ap.add_argument("--artist"); ap.add_argument("--name")
A = ap.parse_args(); MP3 = Path(A.mp3); STEM = A.stem
if A.ghost_half:
    from chartgen import post_snare as PS
    from chartgen.post import GHOST
    _decide = PS.decide
    def decide_half(ft, prm=PS.PARAMS):
        out = _decide(ft, prm); g = out == GHOST
        if g.sum():
            thr = float(np.median(ft["p"][g])); cut = g & (ft["p"] < thr); out = np.where(cut, -1, out)
            print(f"ghost_half: {int(g.sum())} ghosts -> drop {int(cut.sum())} with p < {thr:.3f}, keep {int(g.sum() - cut.sum())}")
        return out
    PS.decide = decide_half
out = Path("test_charts/out"); stats = {}
with gpu_slot(print):
    art, nm = A.artist or "Blues Traveler", A.name or "Hook"
    f = infer.chart_song(MP3, out, ckpt=CK, folder_name=f"{art} - {nm} (chartgen {A.ver})", song_name=f"{nm} ({A.ver})", artist=art, stats_out=stats)
json.dump(stats, open(f / "chartgen_stats.json", "w"), indent=1, default=str); print(f, stats.get("final"))
