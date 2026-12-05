"""Agreement gate (spec item 4): keep MDX23C kit energy only where LarsNet's re-summed kit (candidate larsnet_sum cached stems, DEV only) agrees. Rejection/SI-SDR only."""
import sys, json, numpy as np, soundfile as sf, torch
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr"); sys.path.insert(0, "src")
import bench, drumsep6_core as C
metas = bench.load_items("dev")
LS = bench.ROOT / "stems" / "larsnet_sum" / "dev"
def agree(a, b, mode, p, kt=5, kf=5):
    A, B = C._stft(a), C._stft(b)
    ra = torch.minimum(B.abs() / (A.abs() + 1e-6), torch.tensor(1.0))
    ra = C._smooth(ra, kt, kf)
    if mode == "mdx":   # MDX kit gated by agreement ratio
        return C._istft(A * ra ** p, a.shape[-1])
    return C._istft(A * 0 + torch.sqrt(A.abs() * B.abs() + 0j) * torch.exp(1j * torch.angle(A)), a.shape[-1])  # geometric-mean magnitude, MDX phase
def run(mode, p):
    rows = []; rng = np.random.default_rng(7)
    for m in metas:
        d = bench.ROOT / "bench" / "dev" / m["id"]
        try:
            outs = []
            for n, tag in (("mixperc", "perc"), ("mix", "clean")):
                w = sf.read(d / f"{n}.wav", dtype="float32")[0].T.copy()
                k = C.separate_kit_cfg(w, "mps", {})
                l = sf.read(LS / f"{m['id']}_{tag}.wav", dtype="float32")[0].T
                outs.append(agree(k, l, mode, p).astype(np.float32))
        except Exception as e:
            print("skip", m["id"], e); continue
        Sp, Sc = outs; ref = sf.read(d / "ref.wav", dtype="float32")[0].T
        Ls = Sp - Sc; kit = np.asarray(m["kit_times"], float); rj = []
        for q in m["perc"]:
            P = sf.read(d / f"perc_{q['instrument']}.wav", dtype="float32")[0].T
            r = bench.rejection(P, Ls, q["onsets"], kit, rng)
            if r["rej_unmasked_db"] is not None: rj.append(r["rej_unmasked_db"])
        rows.append((np.mean(rj), bench.sisdr(Sc, ref), bench.sisdr(Sp, ref)))
    a = np.mean(rows, 0); print(f"agree mode={mode} p={p} n={len(rows)} rej={a[0]:.2f} sisdr_clean={a[1]:.2f} sisdr_perc={a[2]:.2f}", flush=True)
for mode, p in (("mdx", 1), ("mdx", 3), ("geo", 1)): run(mode, p)
