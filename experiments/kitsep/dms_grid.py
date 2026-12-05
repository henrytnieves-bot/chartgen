"""Fast DEV-only grid (no chart model): rejection (unmasked mean, dB) and SI-SDR clean/perc per setting. Usage: dms_grid.py dev"""
import sys, json, itertools
sys.path.insert(0, "experiments/kitsep"); sys.path.insert(0, "src"); sys.path.insert(0, "experiments"); sys.path.insert(0, "experiments/instr")
import numpy as np, soundfile as sf
import bench, cand_dual_model_subtract as C, dms_stages as S
split = sys.argv[1]; metas = bench.load_items(split)
data = []
for m in metas:
    d = bench.ROOT / "bench" / split / m["id"]
    mix = sf.read(d / "mix.wav", dtype="float32")[0].T.copy(); mp = sf.read(d / "mixperc.wav", dtype="float32")[0].T.copy()
    try: sc = C.stages(mix, "cpu"); sp = C.stages(mp, "cpu")
    except Exception as e: continue
    data.append((m, d, sf.read(d / "ref.wav", dtype="float32")[0].T.copy(), sc, sp))
print("items with stages:", len(data), flush=True)
def evalcfg(cfg):
    rs, sc_, sp_ = [], [], []; rng = np.random.default_rng(7)
    for m, d, ref, sc, sp in data:
        if cfg == "A": Sc, Sp = sc["A"], sp["A"]
        elif cfg == "K": Sc, Sp = sc["K"].sum(0)[None].repeat(2, 0), sp["K"].sum(0)[None].repeat(2, 0)
        else: Sc, Sp = C.combine(sc, cfg), C.combine(sp, cfg)
        L = Sp - Sc; kit = np.asarray(m["kit_times"], float)
        Ptot = sf.read(d / "mixperc.wav", dtype="float32")[0].T - sf.read(d / "mix.wav", dtype="float32")[0].T
        allon = np.sort(np.concatenate([p["onsets"] for p in m["perc"]]))
        rs.append(bench.rejection(Ptot, L, allon, kit, rng)["rej_unmasked_db"]); sc_.append(bench.sisdr(Sc, ref)); sp_.append(bench.sisdr(Sp, ref))
    return np.mean(rs), np.mean(sc_), np.mean(sp_)
grid = [("A", "A"), ("K", "K")]
for mode in ["min", "geo"]:
    for ub in [False, True]:
        for g in [1, 2, 4]: grid.append((f"{mode}_b{int(ub)}_g{g}", dict(mode=mode, use_b=ub, gamma=g)))
for p, beta, bo, ub in itertools.product([1, 2], [1, 4, 16], [0, 1], [False, True]):
    grid.append((f"wien_p{p}_be{beta}_bo{bo}_b{int(ub)}", dict(mode="wiener", p=p, beta=beta, beta_o=bo, use_b=ub)))
res = {}
for n, c in grid:
    r = evalcfg(c); res[n] = r; print(f"{n:28s} rej {r[0]:6.2f} dB  sisdr clean {r[1]:6.2f} perc {r[2]:6.2f}", flush=True)
json.dump(res, open(f"/Volumes/maxone/chartgen/kitsep/results/dms_grid_{split}.json", "w"), indent=1)
