"""Separate Demucs drum stems (mdb_proc/stems/*.flac) into 6 drum-kit stems with the MDX23C DrumSep model.
Run with the separate env:  /Volumes/maxone/chartgen/instruments/drumsep/venv/bin/python experiments/instr/drumsep_separate.py [dir_in] [dir_out] [device]
Output: <out>/<name>.npz with 6 stems (float16, mono, 44.1k) + seconds of compute.  One track at a time (memory)."""
import sys, time, glob, os
from pathlib import Path
import numpy as np, soundfile as sf, torch, yaml
D = Path("/Volumes/maxone/chartgen/instruments/drumsep")
sys.path.insert(0, str(D / "msst"))
from ml_collections import ConfigDict
from models.mdx23c_tfc_tdf_v3 import TFC_TDF_net
from utils.model_utils import demix

STEMS = ["kick", "snare", "toms", "hh", "ride", "crash"]


def load(device):
    cfg = ConfigDict(yaml.load(open(D / "dl/config.yaml"), Loader=yaml.FullLoader))
    m = TFC_TDF_net(cfg)
    sd = torch.load(D / "dl/drumsep.ckpt", map_location="cpu", weights_only=False)
    m.load_state_dict(sd.get("state_dict", sd) if isinstance(sd, dict) else sd)
    return m.eval().to(device), cfg


def separate_file(m, cfg, path, device):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    assert sr == 44100
    x = np.repeat(x[:, :1], 2, 1).T if x.shape[1] == 1 else x.T
    out = demix(cfg, m, x, torch.device(device), "mdx23c")
    return np.stack([out[k].mean(0) for k in STEMS]).astype(np.float16)


if __name__ == "__main__":
    din = sys.argv[1] if len(sys.argv) > 1 else "/Volumes/maxone/chartgen/instruments/mdb_proc/stems"
    dout = Path(sys.argv[2] if len(sys.argv) > 2 else D / "stems"); dout.mkdir(exist_ok=True, parents=True)
    device = sys.argv[3] if len(sys.argv) > 3 else "cpu"
    m, cfg = load(device)
    for p in sorted(glob.glob(din + "/*.flac")):
        o = dout / (Path(p).stem + ".npz")
        if o.exists(): continue
        t = time.time(); s = separate_file(m, cfg, p, device); dt = time.time() - t
        dur = s.shape[1] / 44100
        np.savez(o, stems=s, sec=dt, dur=dur)
        print(f"{Path(p).stem}: {dur:.0f}s audio in {dt:.0f}s ({dt / dur * 60:.0f}s per min)", flush=True)
