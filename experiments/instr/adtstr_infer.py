"""Stage 1 (runs in the ADT-STR env): transcribe MDB full mixes and Demucs stems with ADT-STR (default greedy decoding).
Saves raw notes [onset s, pitch (ADT-STR custom GM class), velocity] per track/condition to adtstr/raw/{variant}/{cond}/{name}.npy.
MPS memory grows without bound inside one process (shape-varying autoregressive loop), so audio is cut at multiples of the
model's own 2.56 s chunk (identical results to the stock chunking) in pieces of 8 chunks, and the process exits when RSS > 2 GB;
rerun until it prints ALL DONE (driver: adtstr_drive.sh).
Usage: OMP_NUM_THREADS=4 ~/.cache/adtstr/env/bin/python adtstr_infer.py [variant] [cpu|mps]   (CPU default: fast enough; MPS blew the 7 GB footprint cap)
"""
import contextlib, fcntl, json, os, resource, sys, time, gc
from pathlib import Path
import numpy as np
ROOT = Path("/Volumes/maxone/chartgen/instruments")
A = ROOT / "adtstr"
sys.path.insert(0, str(A / "code"))
import torch
from adt_transcriber import ADTTranscriber

variant = sys.argv[1] if len(sys.argv) > 1 else "setting-tau-0.8"
dev = sys.argv[2] if len(sys.argv) > 2 else "cpu"
BS, PIECE = 4, 8
import subprocess
def rss_gb(): return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1e6

@contextlib.contextmanager
def slot():
    cache = Path(os.environ.get("CHARTGEN_CACHE", "/Volumes/maxone/chartgen/cache")); cache.mkdir(parents=True, exist_ok=True)
    n = int(os.environ.get("CHARTGEN_GPU_SLOTS", "2"))
    while True:
        for i in range(n):
            f = open(cache / f"gpu_slot_{i}.lock", "w")
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: f.close(); continue
            try: yield i
            finally: fcntl.flock(f, fcntl.LOCK_UN); f.close()
            return
        time.sleep(5)

def run():
    tr = ADTTranscriber.from_pretrained(str(A / "w"), variant=variant, device=dev)
    stems = {p.stem: p for p in sorted((ROOT / "mdb_proc" / "stems").glob("*.flac"))}
    mixes = {p.stem[:-4]: p for p in sorted((ROOT / "mdb/MDB Drums/audio/full_mix").glob("*_MIX.wav"))}
    csamp = tr.chunk_samples
    for cond, src in (("stem", stems), ("mix", mixes)):
        out = A / "raw" / variant / cond; out.mkdir(parents=True, exist_ok=True)
        for name, p in src.items():
            if (out / f"{name}.npy").exists(): continue
            wav = tr._load_audio(p)
            n = wav.shape[-1]; step = PIECE * csamp; parts = []
            for k, s in enumerate(range(0, n, step)):
                pf = out / f"{name}.part{k}.npy"
                if not pf.exists():
                    t0 = time.time()
                    notes = tr._transcribe_waveform(wav[:, s:s + step].contiguous(), batch_size=BS).cpu().numpy()
                    a = notes[:, [0, 2, 3]] if len(notes) else np.zeros((0, 3))
                    a[:, 0] += s / tr.sample_rate
                    np.save(pf, a)
                    json.dump(dict(audio_s=min(step, n - s) / tr.sample_rate, wall_s=time.time() - t0), open(str(pf) + ".json", "w"))
                    gc.collect(); torch.mps.empty_cache() if dev == "mps" else None
                    if rss_gb() > 3.0:
                        print("restart: rss", rss_gb(), name, k, flush=True); sys.exit(3)
                parts.append(np.load(pf))
            np.save(out / f"{name}.npy", np.concatenate(parts))
            print(cond, name, f"{n/tr.sample_rate:.0f}s", flush=True)
            del wav
    print("ALL DONE", flush=True)

if dev == "mps":
    with slot(): run()
else:
    run()
