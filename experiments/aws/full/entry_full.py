"""Cloud entrypoint (flat code dir). MODE=build | train.
  build: pip-installs what chartgen.dataset needs to import (keeps the image's torch/numpy), then runs build_cache_cloud.py (env: DATA, CACHE_OUT, CACHE_BUCKET, CACHE_PREFIX,
         BUILD_ARGS = extra args e.g. "--val200 200 --seed 0"). Small outputs (songs.json, split_report.json, eval_refs.*, meta.json, events_all.npz) are copied to $OUT/build.
  train: runs exactly ONE train_full_aws.py command: python -u train_full_aws.py $TRAIN_ARGS   ({DATA} and {OUT} are substituted; CACHE_DIR/EVALDIR env are visible to the script).
         Afterwards tars $OUT (without the cache and pack/) into $OUT/pack/<name>_results.tar (<name> parsed from --name).
  Both modes write $OUT/status_<mode>.json {mode, rc, seconds, ...}. Exit code 0 always (so the job's artifacts are synced); rc is in the status file."""
import os, sys, subprocess, json, time, re, shlex, glob
HERE = os.path.dirname(os.path.abspath(__file__))     # the flat code dir in the cloud
MODE = os.environ["MODE"]; DATA = os.environ.get("DATA", "/opt/ml/input/data"); OUT = os.environ.get("OUT", "/opt/ml/checkpoints")
os.makedirs(f"{OUT}/pack", exist_ok=True); t0 = time.time()
def sh(c):
    print(time.strftime("%H:%M:%S"), "+", c, flush=True); return subprocess.run(c, shell=True).returncode
def status(rc, **kw): json.dump({"mode": MODE, "rc": rc, "seconds": time.time() - t0, **kw}, open(f"{OUT}/status_{MODE}.json", "w"), indent=1); print("STATUS", rc, kw, flush=True)
sh("nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null; nproc; free -g | head -2; df -h /opt 2>/dev/null | tail -1; python -V")
if MODE == "build":
    # keep the image's torch / numpy; add only what chartgen.dataset imports (librosa, mido, soundfile, mutagen, pretty_midi) + scipy (chartgen.events); SKIP_PIP=1 for offline tests
    if not os.environ.get("SKIP_PIP"): sh("python -c \"import torch,numpy;print('torch=='+torch.__version__.split('+')[0]);print('numpy=='+numpy.__version__)\" > /tmp/c.txt; cat /tmp/c.txt; "
       "pip install -q -c /tmp/c.txt librosa==0.11.0 mido soundfile mutagen pretty_midi scipy boto3 2>&1 | tail -3")
    os.environ.setdefault("CHARTGEN_DATA", "/opt/work/cg"); os.environ.setdefault("CACHE_OUT", "/opt/work/cache7k")
    rc = sh(f"python -u {HERE}/build_cache_cloud.py --data {shlex.quote(DATA)} {os.environ.get('BUILD_ARGS', '')}")
    co = os.environ["CACHE_OUT"]; os.makedirs(f"{OUT}/build", exist_ok=True)
    for f in ("songs.json", "split_report.json", "meta.json", "eval_refs.json", "eval_refs.npz", "events_all.npz", "CACHE_OK"):
        if os.path.exists(f"{co}/{f}"): sh(f"cp {co}/{f} {OUT}/build/")
    sh(f"ls -la {co}; df -h {co} | tail -1")
    sh(f"cd {OUT} && tar cf pack/build_small.tar.tmp build && mv pack/build_small.tar.tmp pack/build_small.tar")     # one object to fetch
    status(rc)
elif MODE == "train":
    # eval features arrive as a tar (make_evalpack.py bundle): unpack next to it so --evaldir {DATA}/eval works
    sh(f"for t in {DATA}/*/*.tar; do [ -f $t ] && tar xf $t -C $(dirname $t) && echo untarred $t; done; ls {DATA}/*/ | head -40")
    # TRAIN_ARGS may hold several runs separated by ';;' - they run ONE AFTER ANOTHER (never share a GPU between processes)
    rcs, names = [], []
    for args in [a.strip() for a in os.environ["TRAIN_ARGS"].replace("{DATA}", DATA).replace("{OUT}", OUT).split(";;") if a.strip()]:
        m = re.search(r"--name[ =](\S+)", args); name = m.group(1) if m else "run"
        rc = sh(f"python -u {HERE}/train_full_aws.py {args}"); rcs.append(rc); names.append(name)
        sh(f"cd {OUT} && tar cf pack/{name}_results.tar.tmp --exclude=./pack --exclude=./cache --exclude='*.tmp' --exclude='*_step*.pt' $(ls -d */ | grep -v pack) 2>/dev/null; "
           f"cd {OUT} && [ -s pack/{name}_results.tar.tmp ] && mv pack/{name}_results.tar.tmp pack/{name}_results.tar; ls -la pack/")
    status(max(rcs) if rcs else 1, names=names, rcs=rcs)
else: sys.exit(f"unknown MODE {MODE}")
sys.exit(0)
