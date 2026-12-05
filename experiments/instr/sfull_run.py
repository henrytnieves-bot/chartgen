"""Resumable full-STAR feature job (sep only). Run: nohup uv run python experiments/instr/sfull_run.py > /dev/null 2>&1 &
Writes <out>/feats/<id>.npy (f16 [T,84]); log <out>/run.log; skips <out>/skips.json. Reuses pilot features for items the pilot already did."""
import json, os, sys, time
sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
os.environ.setdefault("CHARTGEN_GPU_SLOTS", "2")
import numpy as np
from chartgen import audio, config
import sfull_items as S
from icache_run import sep_chunked, save

SR = config.SAMPLE_RATE
O = S.OUT


def main():
    from common import gpu_slot
    os.makedirs(O + "/feats", exist_ok=True)
    f = open(O + "/run.log", "a", buffering=1)
    def log(m):
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}\n")
    its = S.items()
    sp = O + "/skips.json"
    skips = json.load(open(sp)) if os.path.exists(sp) else {}
    log(f"start: {len(its)} items, {len(skips)} previously skipped")
    done = 0; t00 = time.time(); n_new = 0
    for k, it in enumerate(its):
        fp = f"{O}/feats/{it['id']}.npy"
        if os.path.exists(fp) or it["id"] in skips:
            done += 1; continue
        pp = f"{S.PILOT}/{it['id']}.npy"
        try:
            if os.path.exists(pp):
                save(fp, np.load(pp)); log(f"reuse pilot {it['id']}"); done += 1; continue
            t0 = time.time()
            x = audio.load_audio(it["audio"])
            if x.shape[1] < SR:
                raise ValueError(f"too short {x.shape[1]/SR:.2f}s")
            with gpu_slot(log):
                s = sep_chunked(x)
            save(fp, audio.features(s["drums"].mean(0)).astype(np.float16))
            n_new += 1; done += 1
            log(f"[{k+1}/{len(its)}] {it['id']} {x.shape[1]/SR:.0f}s {time.time()-t0:.1f}s (avg {(time.time()-t00)/n_new:.1f}s/new)")
        except Exception as e:
            skips[it["id"]] = repr(e)[:200]; log(f"SKIP {it['id']} {e!r}")
            json.dump(skips, open(sp + ".tmp", "w")); os.replace(sp + ".tmp", sp)
    log(f"done: {done}/{len(its)} skipped {len(skips)}")


if __name__ == "__main__":
    main()
