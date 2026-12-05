"""SageMaker entry: process raw chart packages with the UNCHANGED chartgen.dataset.process_package (same code as `chartgen build`), on the cloud GPU.
Input channels: code (this tarball), raw (shard_*.tar of .sng packages), optional parity (parity.tar: a few packages already processed locally + their .npz).
Output (under /opt/ml/checkpoints/proc, synced to the private bucket): <shard>_out.tar = processed/*.npz + processed/stems/*.opus + index_<shard>.jsonl."""
import os, sys, subprocess, json, glob, time, shutil
DATA = os.environ.get("DATA", "/opt/ml/input/data"); OUT = os.environ.get("OUT", "/opt/ml/checkpoints") + "/proc"
WORK = os.environ.get("WORK", "/opt/work/cg"); os.environ["CHARTGEN_DATA"] = WORK; W = int(os.environ.get("WORKERS", "4"))
def sh(c):
    print("+", c, flush=True); return subprocess.run(c, shell=True).returncode

def setup():
    if sh("which ffmpeg") != 0:
        sh("apt-get update -qq > /dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg > /dev/null 2>&1")
    if sh("which ffmpeg") != 0:
        sh("pip install -q imageio-ffmpeg && ln -sf $(python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())') /usr/local/bin/ffmpeg")
    # keep the image's own torch / torchaudio / numpy (they match its GPU); only add what is missing
    sh("python -c \"import torch,torchaudio,numpy;print('torch=='+torch.__version__.split('+')[0]);print('torchaudio=='+torchaudio.__version__.split('+')[0]);print('numpy=='+numpy.__version__)\" > /tmp/c.txt; cat /tmp/c.txt; "
       "pip install -q -c /tmp/c.txt demucs==4.1.0 librosa==0.11.0 mido==1.3.3 soundfile mutagen pretty_midi 2>&1 | tail -3")
    sh("ffmpeg -version | head -1; ffmpeg -hide_banner -encoders 2>/dev/null | grep -c libopus; python -c 'import demucs,librosa,torch,numpy;print(demucs.__version__, librosa.__version__, torch.__version__, numpy.__version__, torch.cuda.get_device_name(0))'; nproc; free -g | head -2")

def work(a):
    path, gid = a
    from pathlib import Path
    from chartgen.dataset import process_package
    t = time.time()
    rec = process_package(Path(path), {"groupId": gid} if gid is not None else None)
    rec["sec"] = round(time.time() - t, 1); return rec

def run(files, pool, tag):
    G = json.load(open("groups.json")); t0 = time.time(); recs = []; n = len(files)
    for i, rec in enumerate(pool.imap_unordered(work, [(f, G.get(os.path.basename(f)[:-4])) for f in files])):
        recs.append(rec)
        if (i + 1) % 20 == 0 or i + 1 == n or rec["status"] != "ok":
            el = time.time() - t0
            print(f"{time.strftime('%H:%M:%S')} {tag} [{i+1}/{n}] {rec['status']} {rec.get('sec')}s  {el/(i+1):.2f} s/song wall  {rec.get('error','')}", flush=True)
    return recs

def parity():
    import numpy as np
    os.makedirs(f"{WORK}/par", exist_ok=True); sh(f"tar xf {DATA}/parity/parity.tar -C {WORK}/par")
    files = sorted(glob.glob(f"{WORK}/par/raw/*.sng")); return files

if __name__ == "__main__":
    if os.environ.get("SKIP_SETUP"): sh("ffmpeg -version | head -1; python -c 'import demucs,librosa,torch,numpy;print(demucs.__version__, librosa.__version__, torch.__version__, numpy.__version__, torch.cuda.get_device_name(0))'")
    else: setup()
    sys.path.insert(0, "."); from chartgen import config; config.ensure_dirs()
    import numpy as np
    from multiprocessing import get_context
    os.makedirs(OUT, exist_ok=True); P = f"{WORK}/processed"
    with get_context("spawn").Pool(W) as pool:
        if os.path.exists(f"{DATA}/parity/parity.tar"):
            files = parity(); recs = run(files, pool, "parity"); rep = []
            for r in recs:
                ref = np.load(f"{WORK}/par/ref/{r['md5']}.npz"); new = np.load(f"{P}/{r['md5']}.npz") if r["status"] == "ok" else None
                if new is None: rep.append({"md5": r["md5"], "status": r["status"], "error": r.get("error")}); continue
                d = {"md5": r["md5"], "status": r["status"], "frames": [int(ref["feats"].shape[0]), int(new["feats"].shape[0])]}
                if ref["feats"].shape == new["feats"].shape:
                    a, b = ref["feats"].astype(np.float32), new["feats"].astype(np.float32); e = np.abs(a - b)
                    d.update(feats_mean_abs=float(e.mean()), feats_p99_abs=float(np.percentile(e, 99)), feats_max_abs=float(e.max()), feats_ref_mean=float(np.abs(a).mean()),
                             env_mean_abs=float(np.abs(ref["env"].astype(np.float32) - new["env"].astype(np.float32)).mean()))
                d["labels_equal"] = bool(all(np.array_equal(ref[k], new[k]) for k in ref.files if k.endswith("_times") or k.endswith("_pads") or k in ("kick2x", "beats", "downbeats")))
                d["sync_new"] = r.get("sync"); rep.append(d); print("PARITY", json.dumps(d), flush=True)
            json.dump(rep, open(f"{OUT}/parity_report.json", "w"), indent=1)
            for r in recs:
                for f in (f"{P}/{r['md5']}.npz", f"{P}/stems/{r['md5']}.opus"):
                    if os.path.exists(f): os.remove(f)
        only = set(filter(None, os.environ.get("SHARDS", "").split(",")))      # e.g. SHARDS=shard_01,shard_02 ; empty = all
        for sh_tar in sorted(glob.glob(f"{DATA}/raw/*.tar")):
            name = os.path.basename(sh_tar)[:-4]
            if only and name not in only: continue
            pass; rd = f"{WORK}/in_{name}"; os.makedirs(rd, exist_ok=True); sh(f"tar xf {sh_tar} -C {rd}")
            files = sorted(glob.glob(f"{rd}/*.sng")); print(name, len(files), "packages", flush=True)
            recs = run(files, pool, name)
            with open(f"{P}/index_{name}.jsonl", "w") as f:
                for r in recs: f.write(json.dumps(r) + "\n")
            from collections import Counter
            print(name, "DONE", dict(Counter(r["status"] for r in recs)), flush=True)
            sh(f"cd {WORK} && tar cf {OUT}/{name}_out.tar.tmp processed && mv {OUT}/{name}_out.tar.tmp {OUT}/{name}_out.tar && ls -la {OUT}/ | tail -5")
            shutil.rmtree(rd, ignore_errors=True); shutil.rmtree(P, ignore_errors=True); config.ensure_dirs()
    print("ALL DONE", flush=True)
