"""Fast DEV-only gate tuning on cached model outputs: rejection / spectral rejection / SI-SDR (no chart model).
usage: ds6_fast.py '<cfg dict json>' [more cfgs...]  (items whose MDX stems are not cached are skipped)"""
import sys, json, numpy as np, soundfile as sf
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "src")
import bench, drumsep6_core as C
R = bench.ROOT
metas = bench.load_items("dev")
def run(cfg):
    rows = []
    rng = np.random.default_rng(7)
    for m in metas:
        d = R / "bench" / "dev" / m["id"]
        try:
            Sp = C.separate_kit_cfg(sf.read(d/"mixperc.wav", dtype="float32")[0].T.copy(), "mps", cfg)
            Sc = C.separate_kit_cfg(sf.read(d/"mix.wav", dtype="float32")[0].T.copy(), "mps", cfg)
        except Exception as e:
            continue
        ref = sf.read(d/"ref.wav", dtype="float32")[0].T
        Ls = Sp - Sc; kit = np.asarray(m["kit_times"], float)
        rj, sp = [], []
        for p in m["perc"]:
            P = sf.read(d/f"perc_{p['instrument']}.wav", dtype="float32")[0].T
            r = bench.rejection(P, Ls, p["onsets"], kit, rng)
            if r["rej_unmasked_db"] is not None: rj.append(r["rej_unmasked_db"]); sp.append(r["spec_rej_unmasked_db"])
        rows.append((m["id"], np.mean(rj), np.mean(sp), bench.sisdr(Sc, ref), bench.sisdr(Sp, ref), bench.logmel_dist(Sc, ref)))
    a = np.array([r[1:] for r in rows])
    return len(rows), a.mean(0), rows
if __name__ == "__main__":
    for c in sys.argv[1:]:
        cfg = json.loads(c); n, a, rows = run(cfg)
        print(f"{c}\n  n={n} rej={a[0]:.2f} spec_rej={a[1]:.2f} sisdr_clean={a[2]:.2f} sisdr_perc={a[3]:.2f} logmel={a[4]:.2f}", flush=True)
