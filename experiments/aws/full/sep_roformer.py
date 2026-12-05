"""Local BS-Roformer-SW drum separation (one-off quality stems). Run with the separate env so the project venv is untouched:
  $CHARTGEN_DATA/tools/sepvenv/bin/python experiments/aws/full/sep_roformer.py <audio> <out_drums.wav>
(path contains experiments/ so memguard watches it)."""
import sys, os, glob, shutil, time, tempfile
from audio_separator.separator import Separator
src, dst = sys.argv[1], sys.argv[2]
DATA = os.environ.get("CHARTGEN_DATA_ROOT") or os.environ.get("CHARTGEN_DATA") or "/Volumes/maxone/chartgen"
os.makedirs(f"{DATA}/tmp", exist_ok=True)
tmp = tempfile.mkdtemp(prefix="rof_", dir=f"{DATA}/tmp"); t = time.time()
sep = Separator(model_file_dir=f"{DATA}/tools/sepmodels", output_dir=tmp, output_format="WAV")  # downloads the model on first use
sep.load_model(model_filename="BS-Roformer-SW.ckpt")
outs = sep.separate(src)
d = [o for o in outs if "(drums)" in o.lower()]
assert d, outs
shutil.move(os.path.join(tmp, os.path.basename(d[0])), dst); shutil.rmtree(tmp)
print(f"drums -> {dst}  ({time.time() - t:.0f}s)", flush=True)
