"""Report for osc_run results (experiments 1-4).  uv run python experiments/instr/osc_report.py  -> osc/report.txt, osc/report.json"""
import sys, os, json, glob, pickle
sys.path.insert(0, "experiments/instr")
import numpy as np
OUT = "/Volumes/maxone/chartgen/instruments/osc/"
CLS = {"cym": ["hihat", "ride", "crash"], "tom": ["high", "low"]}
lines = []; J = {}
def P(s=""): print(s); lines.append(s)

def load_task(task):
    d = {}
    d["icm"] = dict(np.load(OUT + f"ic_{task}_meta.npz")); d["rm"] = dict(np.load(OUT + f"real_{task}_meta.npz"))
    return d
def conf(y, p, K):
    M = np.zeros((K, K), np.int64)
    np.add.at(M, (y, p), 1); return M
def balacc(M):
    n = M.sum(1); ok = n > 0
    return float((np.diag(M)[ok] / n[ok]).mean())
def recalls(M): n = M.sum(1); return [round(float(M[i, i] / n[i]), 3) if n[i] else None for i in range(len(n))]

def files(task, job, v):
    return sorted(glob.glob(OUT + f"res/{task}_{job}_{v}_s*.npz"))

def real_probs(task, scheme, v, seed_i, rm):
    """Return p_real [N,K] composed per scheme for seed index (None if files missing)."""
    drum = np.array([int(n.split("/")[1][1]) if n.startswith("enst") else 0 for n in rm["names"]])[rm["track"]]
    enst = rm["bench"] == "enst"; mdbm = rm["bench"] == "mdb"
    def get(job):
        f = files(task, job, v)
        if seed_i >= len(f): return None
        return np.load(f[seed_i])
    p = None
    def put(rows, z, key="p_real"):
        nonlocal p
        if z is None: return False
        if p is None: p = np.full((len(rm["y"]), z[key].shape[1]), np.nan, np.float32)
        p[rows] = z[key][rows]; return True
    if scheme == "e1": ok = put(np.ones(len(drum), bool), get("e1"))
    elif scheme in ("e2", "e3"):
        ok = True
        for d in (1, 2, 3): ok &= put(enst & (drum == d), get(f"{scheme}_d{d}"))
        ok &= put(mdbm, get("e2_enst2mdb" if scheme == "e2" else "e3_all"))
    elif scheme == "mdb2enst": ok = put(enst, get("e2_mdb2enst"))
    return p if ok else None

def det_probs(task, scheme, v, seed_i, dm):
    names = dm["names"]; tr = dm["track"]
    drum = np.array([int(n.split("/")[1][1]) if n.startswith("enst") else 0 for n in names])[tr]
    enst = dm["bench"] == "enst"; mdbm = ~enst
    def get(job):
        f = files(task, job, v)
        return np.load(f[seed_i]) if seed_i < len(f) else None
    p = None; ok = True
    def put(rows, z):
        nonlocal p
        if z is None: return False
        if p is None: p = np.full((len(drum), z["p_det"].shape[1]), np.nan, np.float32)
        p[rows] = z["p_det"][rows]; return True
    if scheme == "e1": ok = put(np.ones(len(drum), bool), get("e1"))
    elif scheme in ("e2", "e3"):
        for d in (1, 2, 3): ok &= put(enst & (drum == d), get(f"{scheme}_d{d}"))
        ok &= put(mdbm, get("e2_enst2mdb" if scheme == "e2" else "e3_all"))
    return p if ok else None

def nseeds(task, v): return len(files(task, "e1", v))

def report_task(task):
    K = len(CLS[task]); d = load_task(task); icm, rm = d["icm"], d["rm"]; cn = CLS[task]
    z0 = {v: files(task, "e1", v) for v in ("lr", "cnn", "cnnctx")}
    dev_idx = np.load(z0["lr"][0] if z0["lr"] else z0["cnn"][0])["dev_idx"]
    dsrc, dcond, dy = icm["source"][dev_idx], icm["cond"][dev_idx], icm["y"][dev_idx]
    enst = rm["bench"] == "enst"; mdbm = rm["bench"] == "mdb"; realb = rm["real"].astype(bool); y = rm["y"]
    P(f"\n===== TASK {task}: classes {cn} =====")
    tests = {"IC dev sep E-GMD": ("ic", (dsrc == "egmd") & (dcond == "sep")), "IC dev sep STAR": ("ic", (dsrc == "star") & (dcond == "sep")),
             "IC dev clean E-GMD": ("ic", (dsrc == "egmd") & (dcond == "clean")), "IC dev clean STAR": ("ic", (dsrc == "star") & (dcond == "clean")),
             "MDB sep": ("real", mdbm), "ENST sep all": ("real", enst), "ENST sep real-backing": ("real", enst & realb)}
    def evalset(kind, mask, pic, preal):
        pp, yy = (pic, dy) if kind == "ic" else (preal, y)
        return conf(yy[mask], pp[mask].argmax(1), K)
    def show(title, scheme, tlist, only=None):
        P(f"\n--- {title}")
        for v in ("lr", "cnn", "cnnctx"):
            n = nseeds(task, v)
            for tname in tlist:
                kind, mask = tests[tname]; Ms = []
                for si in range(n):
                    if kind == "ic":
                        if scheme != "e1": continue
                        z = np.load(files(task, "e1", v)[si]); pic = z["p_ic"]; M = conf(dy[mask], pic[mask].argmax(1), K)
                    else:
                        pr = real_probs(task, scheme, v, si, rm)
                        if pr is None: continue
                        mm = mask & ~np.isnan(pr[:, 0]);
                        if mm.sum() == 0: continue
                        M = conf(y[mm], pr[mm].argmax(1), K)
                    Ms.append(M)
                if not Ms: continue
                ba = [balacc(M) for M in Ms]; Mm = np.mean(Ms, 0)
                rec = np.mean([[r if r is not None else np.nan for r in recalls(M)] for M in Ms], 0)
                P(f"{v:7s} {tname:23s} n={int(Ms[0].sum()):6d} per-class n={Ms[0].sum(1).tolist()} balacc {np.mean(ba):.3f} (sd {np.std(ba):.3f}, {len(ba)} seeds) recall {dict(zip(cn, np.round(rec, 3).tolist()))} conf(rows true {cn}, cols pred, mean over seeds) {np.round(Mm).astype(int).tolist()}")
                J[f"{task}/{scheme}/{v}/{tname}"] = {"balacc_mean": float(np.mean(ba)), "balacc_sd": float(np.std(ba)), "balacc_seeds": ba, "recall": np.round(rec, 3).tolist(), "conf_mean": np.round(Mm).astype(int).tolist(), "n": Ms[0].sum(1).tolist()}
    P("EXPERIMENT 1: train ICache train (E-GMD + STAR, sep+clean), test on dev / real"); show("exp1", "e1", list(tests))
    if task == "cym":
        P("\nEXPERIMENT 2 (cross-validation, used ONLY to measure how much real data helps): real only")
        show("2a leave-one-drummer-out on ENST (3 folds pooled) / ENST->MDB", "e2", ["MDB sep", "ENST sep all", "ENST sep real-backing"])
        show("2b MDB->ENST (train on MDB only)", "mdb2enst", ["ENST sep all", "ENST sep real-backing"])
        P("\nEXPERIMENT 3: ICache + real (joint 50/50) -- ENST rows scored by the fold whose training excluded that track's drummer; MDB by IC+all-ENST")
        show("exp3", "e3", ["MDB sep", "ENST sep all", "ENST sep real-backing"])

# ---------- experiment 4
TOL = 0.05
def exp4():
    rm = dict(np.load(OUT + "real_cym_meta.npz")); dm = dict(np.load(OUT + "det_meta.npz")); names = rm["names"]
    dnames = dm["names"]; dtr = dm["track"]; dt = dm["time"]; dpad = dm["pad"]
    # events per track
    ev = {}
    for i in range(len(dt)): ev.setdefault(int(dtr[i]), []).append(i)
    ref = {}
    for i in range(len(rm["y"])): ref.setdefault(str(names[rm["track"][i]]), []).append(i)
    dname2id = {str(n): i for i, n in enumerate(dnames)}
    def conf4(pred_cls, sel):
        """pred_cls: class per det event (0,1,2) ; sel(trackname)->bool"""
        M = np.zeros((3, 4), np.int64)
        for tn, rows in ref.items():
            if not sel(tn): continue
            ids = ev.get(dname2id[tn], []); et = dt[ids] if ids else np.zeros(0)
            for r in rows:
                col = 3
                if len(et):
                    j = int(np.argmin(np.abs(et - rm["time"][r])))
                    if abs(et[j] - rm["time"][r]) <= TOL: col = int(pred_cls[ids[j]])
                M[int(rm["y"][r]), col] += 1
        return M
    isreal = lambda tn: tn.startswith("enst/") and "_MIDI-" not in tn
    sels = {"ENST sep all": lambda tn: tn.startswith("enst/"), "ENST sep real-backing": isreal, "MDB sep": lambda tn: tn.startswith("mdb/")}
    base_cls = np.array([{3: 0, 5: 1, 7: 2}[int(p)] for p in dpad])
    out = {"inst_all_own": {}}
    P("\n===== EXPERIMENT 4: inst_all detections re-coloured by the classifier (rows true hihat/ride/crash; cols pred hihat/ride/crash/none) =====")
    for sn, s in sels.items():
        M = conf4(base_cls, s); out["inst_all_own"][sn] = M.tolist(); P(f"inst_all own          {sn:23s} {M.tolist()}")
    exp_enst = [[6506, 1226, 67, 1419], [20, 1399, 16, 274], [72, 371, 146, 115]]
    P(f"  check vs brief (ENST all): {'MATCH' if out['inst_all_own']['ENST sep all'] == exp_enst else 'MISMATCH expected ' + str(exp_enst)}")
    for scheme in ("e1", "e3", "e2"):
        for v in ("lr", "cnn", "cnnctx"):
            n = nseeds("cym", v); Ms = {sn: [] for sn in sels}
            for si in range(n):
                p = det_probs("cym", scheme, v, si, dm)
                if p is None: continue
                cls = p.argmax(1)
                for sn, s in sels.items(): Ms[sn].append(conf4(cls, s))
            for sn in sels:
                if not Ms[sn]: continue
                Mm = np.mean(Ms[sn], 0)
                tot = Mm[:, :3]; acc = np.trace(tot) / tot.sum()
                dg = [float(np.trace(M[:, :3])) for M in Ms[sn]]
                P(f"{scheme} {v:7s}{sn:24s} mean-of-{len(Ms[sn])}-seeds {np.round(Mm).astype(int).tolist()} detected-hit colour acc {acc:.3f} (diag counts per seed {[int(x) for x in dg]})")
                out[f"{scheme}/{v}/{sn}"] = {"conf_mean": np.round(Mm).astype(int).tolist(), "colour_acc_detected": float(acc), "diag_per_seed": dg}
    J["exp4"] = out

if __name__ == "__main__":
    for t in ("cym", "tom"):
        if glob.glob(OUT + f"res/{t}_e1_*"): report_task(t)
    if glob.glob(OUT + "res/cym_e1_*"): exp4()
    open(OUT + "report.txt", "w").write("\n".join(lines)); json.dump(J, open(OUT + "report.json", "w"), indent=1)
