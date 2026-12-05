"""SageMaker entrypoint: runs the commands of jobsets.json[$JOBSET] (CONC at a time on the one GPU); logs to stdout and /opt/ml/checkpoints/logs."""
import json, os, subprocess, sys, time
js = json.load(open("jobsets.json"))[os.environ["JOBSET"]]; conc = int(os.environ.get("CONC", js.get("conc", 2)))
DATA = os.environ.get("DATA", "/opt/ml/input/data/data"); OUT = os.environ.get("OUT", "/opt/ml/checkpoints")
os.makedirs(f"{OUT}/logs", exist_ok=True)
subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; nproc; free -g | head -2; ls -la " + DATA + "/*", shell=True)
def pack():   # one tarball of everything finished so far (single object to fetch); rewritten after every command
    os.makedirs(f"{OUT}/pack", exist_ok=True); t = f"{OUT}/pack/{os.environ['JOBSET']}_results.tar"
    subprocess.run(f"cd {OUT} && tar cf {t}.tmp --exclude=pack --exclude='*.tmp' . && mv {t}.tmp {t}", shell=True)
    print(time.strftime("%H:%M:%S"), "PACKED", os.path.getsize(t) // 2**20, "MB", flush=True)
subprocess.run(f"for t in {DATA}/*/*.tar; do [ -f $t ] && tar xf $t -C $(dirname $t) && echo untarred $t; done; ls {DATA}/*/ | head -60", shell=True)
NGPU = max(1, len(subprocess.run("nvidia-smi -L", shell=True, capture_output=True, text=True).stdout.strip().splitlines()))
todo = [c.replace("{DATA}", DATA).replace("{OUT}", OUT) for c in js["cmds"]]; running = []; fails = 0
if os.environ.get("ONLY"): todo = [todo[int(i)] for i in os.environ["ONLY"].split(",")]     # subset of the job set, by index
while todo or running:
    while todo and len(running) < conc:
        c = todo.pop(0); print(time.strftime("%H:%M:%S"), "START", c, flush=True)
        g = min(range(NGPU), key=lambda i: sum(1 for r in running if r[2] == i))      # least-loaded GPU
        print(time.strftime("%H:%M:%S"), "  on GPU", g, flush=True)
        running.append((c, subprocess.Popen("python -u " + c, shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}), g))
    time.sleep(5)
    for c, p, g in list(running):
        if p.poll() is not None:
            running.remove((c, p, g)); fails += p.returncode != 0
            print(time.strftime("%H:%M:%S"), "END rc=%d" % p.returncode, c, flush=True)
            pack()
json.dump({"fails": fails}, open(f"{OUT}/logs/status_{os.environ['JOBSET']}.json", "w")); pack()
print("ALL DONE fails=%d" % fails, flush=True); sys.exit(0)
