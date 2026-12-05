"""Build the ~7k-song training cache from tars of processed songs (cloud, CPU only; also runs locally for tests).

INPUT  every *.tar under $DATA/*/ (and $DATA/*.tar):
  old_npz_<k>.tar   members processed/<md5>.npz                         (origin "old"; tar basename starts with "old")
  old_meta.tar      index_old.jsonl (all local index records), val_frozen.json
  shard_XX_out.tar  processed/<md5>.npz, processed/stems/<md5>.opus (never read), processed/index_shard_XX.jsonl   (origin "new")
  Tars are opened with random access (header scan only, no extraction to disk) and every .npz is read straight out of its tar once.
OUTPUT ($CACHE_OUT, default /opt/work/cache7k):
  feats.npy   float16 [N,84]   y2.npy uint8 [N,8] (round(2*target))   mask.npy uint8 [N,8]   (np.load(mmap_mode="r")-able)
  songs.json  list of {md5,start,len,split,origin,key,artist,name,charter,groupId,sync_offset,shift,n_notes,n_kick2x,dup_reason}
              split in {val31, val200, tune60, train, dropped_dup}; dropped_dup songs are NOT in feats (start=-1)
  events_all.npz   times/pads/offs and k2/k2offs for every cached song (indexed by order of songs.json entries with start>=0): label-shifted
                   expert times, pads, kick2x times == what experiments/common.Corpus.ref() uses
  eval_refs.npz / eval_refs.json   for every val31/val200/tune60 song: <md5>_t (shifted expert times), <md5>_p (pads int8), <md5>_k (shifted kick2x)
  split_report.json, meta.json (bias, counts, args, versions), CACHE_OK (written last)
  If $CACHE_BUCKET is set every file is uploaded with boto3 to s3://$CACHE_BUCKET/$CACHE_PREFIX/ (multipart).
SONG KEY: lower-case NFKD text with accents removed, <tag ...> markup removed (e.g. <color=#fff>), '&'->'and', every non-alphanumeric
  run -> one space, whitespace collapsed; key = norm(artist)+'|'+norm(name); if both are empty the key is 'md5:<md5>' (never matches another).
SPLITS (deterministic; numpy default_rng(seed)): see split_report.json.  val31 = split_records() rule applied to the OLD ok songs (md5 or groupId in
  val_frozen.json).  A new chart whose groupId is in val_frozen is also treated as a val31 duplicate.  val200 = --val200 NEW ok songs, one per key,
  key not in val31, drawn from md5-sorted candidates by rng permutation.  Every other chart whose key equals a val31/val200 key -> dropped_dup.
  tune60 = --tune60 songs (distinct keys) drawn from what is left (old or new) by a second rng; they are NOT used for training (split "tune60").
LABELS: exactly experiments/common.build_cache: bias = median(sync.offset) over split=="train" records (or --bias), shift = sync.offset - bias,
  y,mask = dataset.frame_targets(expert_times+shift, expert_pads, kick2x+shift, T)."""
import argparse, glob, io, json, os, re, sys, tarfile, time, unicodedata, types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("CHARTGEN_DATA", "/tmp/chartgen_unused")
try:
    from chartgen.dataset import frame_targets
except ImportError as e:      # image lacks librosa / mido / soundfile ...: only frame_targets (pure numpy) is needed from this module
    print("WARN chartgen.dataset import failed (%s); stubbing audio libs" % e, flush=True)
    class _Stub(types.ModuleType):
        def __getattr__(self, k):
            if k.startswith("__"): raise AttributeError(k)
            return _Stub(k)
    for n in ("librosa", "soundfile", "mido", "mutagen", "pretty_midi"):
        try: __import__(n)
        except ImportError: sys.modules[n] = _Stub(n)
    from chartgen.dataset import frame_targets
from chartgen.labels import N_CLASSES
log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)

_TAG = re.compile(r"<\s*/?\s*[A-Za-z][^>]*>")
def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = _TAG.sub(" ", s).lower().replace("&", " and ")
    return " ".join(re.sub(r"[\W_]+", " ", s).split())
def song_key(r) -> str:
    a, n = norm(r.get("artist")), norm(r.get("name"))
    return f"{a}|{n}" if (a or n) else "md5:" + r["md5"]


def scan(paths):
    """-> recs {md5: record (+origin)}, npz {md5: (tarfile, member)}, frozen dict|None. Header scan only."""
    recs, npz, frozen, handles, dups = {}, {}, None, {}, 0
    def add(r, origin):
        nonlocal dups
        if r["md5"] in recs:
            dups += 1
            if recs[r["md5"]]["origin"] == "old" or origin == "new": return    # keep the old copy
        recs[r["md5"]] = {**r, "origin": origin}
    for p in paths:
        tf = tarfile.open(p, "r:*"); handles[p] = tf; n = 0
        for m in tf.getmembers():
            b = os.path.basename(m.name)
            if m.isfile() and b.endswith(".npz") and "/stems/" not in m.name:
                npz.setdefault(b[:-4], (tf, m)); n += 1
            elif m.isfile() and b.startswith("index") and b.endswith(".jsonl"):
                origin = "old" if b == "index_old.jsonl" else "new"
                for l in tf.extractfile(m).read().decode().splitlines():
                    if l.strip(): add(json.loads(l), origin)
            elif m.isfile() and b == "val_frozen.json":
                frozen = json.loads(tf.extractfile(m).read())
        log(f"scanned {os.path.basename(p)}: {n} npz members")
    return recs, npz, frozen, handles, dups


def make_splits(recs, npz, frozen, a):
    md5s = set(frozen["md5"]) if frozen else set(); gids = {g for g in (frozen["groupId"] if frozen else []) if g is not None}
    is_fz = lambda r: r["md5"] in md5s or (r.get("groupId") is not None and r.get("groupId") in gids)
    stats = {"index_records": len(recs), "status_counts": {}}
    for r in recs.values(): stats["status_counts"][r["status"]] = stats["status_counts"].get(r["status"], 0) + 1
    ok = {}
    for m, r in sorted(recs.items()):
        if r["status"] != "ok": continue
        if m not in npz: stats["ok_without_npz"] = stats.get("ok_without_npz", 0) + 1; continue
        if not isinstance(r.get("sync"), dict) or "offset" not in r["sync"]: stats["ok_without_sync"] = stats.get("ok_without_sync", 0) + 1; continue
        r["key"] = song_key(r); ok[m] = r
    split = {m: None for m in ok}; reason = {}
    for m, r in ok.items():
        if r["origin"] == "old" and is_fz(r): split[m] = "val31"
    val_keys = {ok[m]["key"] for m in ok if split[m] == "val31"}
    for m, r in ok.items():          # new charts of a frozen val group (groupId) are the same song as val31
        if r["origin"] == "new" and is_fz(r): split[m] = "dropped_dup"; reason[m] = "groupId_of_val31"
    rng = np.random.default_rng(a.seed)
    cand = sorted(m for m, r in ok.items() if r["origin"] == "new" and split[m] is None and r["key"] not in val_keys and not r["key"].startswith("md5:"))
    picked = []
    for i in rng.permutation(len(cand)):
        m = cand[int(i)]
        if ok[m]["key"] in val_keys: continue
        split[m] = "val200"; val_keys.add(ok[m]["key"]); picked.append(m)
        if len(picked) >= a.val200: break
    stats["val200_requested"] = a.val200; stats["val200_got"] = len(picked)
    val_gids = {r["groupId"] for m, r in ok.items() if split[m] in ("val31", "val200") and r.get("groupId") is not None}
    for m, r in ok.items():
        if split[m] is None and r["key"] in val_keys: split[m] = "dropped_dup"; reason[m] = "key_of_val31_or_val200"
        elif split[m] is None and r.get("groupId") is not None and r["groupId"] in val_gids: split[m] = "dropped_dup"; reason[m] = "groupId_of_val31_or_val200"
    pool = sorted(m for m in ok if split[m] is None); rng2 = np.random.default_rng(a.seed + 1); tkeys = set(); nt = 0
    for i in rng2.permutation(len(pool)):
        m = pool[int(i)]
        if nt >= a.tune60: break
        if ok[m]["key"] in tkeys: continue
        split[m] = "tune60"; tkeys.add(ok[m]["key"]); nt += 1
        if nt >= a.tune60: break
    for m in pool:
        if split[m] is None: split[m] = "train"
    return ok, split, reason, stats


def read_npz(raw):
    z = np.load(io.BytesIO(raw))
    return {k: z[k] for k in ("feats", "expert_times", "expert_pads", "kick2x") if k in z.files}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("DATA", "/opt/ml/input/data")); ap.add_argument("--out", default=os.environ.get("CACHE_OUT", "/opt/work/cache7k"))
    ap.add_argument("--val200", type=int, default=200); ap.add_argument("--tune60", type=int, default=60); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bias", type=float, default=None, help="override the offset bias (testing; default median over the train records)")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(); t0 = time.time()
    paths = sorted(set(glob.glob(f"{a.data}/*/*.tar") + glob.glob(f"{a.data}/*.tar")))
    log(f"{len(paths)} tars: {[os.path.basename(p) for p in paths]}"); assert paths, "no tars found"
    recs, npz, frozen, handles, dups = scan(paths)
    ok, split, reason, stats = make_splits(recs, npz, frozen, a)
    if frozen is None: log("WARN no val_frozen.json found: val31 is empty")
    # frames per song (index "frames"; verified against the real array later)
    for m, r in ok.items():
        if not r.get("frames"):
            tf, mem = npz[m]; r["frames"] = int(read_npz(tf.extractfile(mem).read())["feats"].shape[0])
    train_recs = [r for m, r in ok.items() if split[m] == "train"]
    bias = a.bias if a.bias is not None else float(np.median([r["sync"]["offset"] for r in train_recs]))
    log(f"{len(ok)} ok songs; train {len(train_recs)}; bias {bias:.6f}" + (" (override)" if a.bias is not None else ""))
    order = sorted(m for m in ok if split[m] != "dropped_dup"); start, o = {}, 0
    for m in order: start[m] = o; o += int(ok[m]["frames"])
    N = o; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    feats = np.lib.format.open_memmap(out / "feats.npy", "w+", np.float16, (N, 84))
    y2 = np.lib.format.open_memmap(out / "y2.npy", "w+", np.uint8, (N, N_CLASSES)); mask = np.lib.format.open_memmap(out / "mask.npy", "w+", np.uint8, (N, N_CLASSES))
    log(f"cache arrays: N={N} frames ({N * 84 * 2 / 1e9:.1f} GB feats)")
    ev = {}                                                                  # md5 -> (times, pads, k2) label-shifted
    plan = {}
    for m in order: tf, mem = npz[m]; plan.setdefault(id(tf), (tf, []))[1].append((mem.offset_data, m, mem))
    done = 0; ex = ThreadPoolExecutor(a.threads)
    def flush_one(win):
        nonlocal done
        _write(win.pop(0), ok, start, feats, y2, mask, bias, ev); done += 1
        if done % 200 == 0: log(f"cache {done}/{len(order)} ({time.time() - t0:.0f}s)")
    for tf, items in plan.values():
        items.sort(key=lambda x: x[0]); win = []                 # sequential reads in tar order, decompression in a thread pool
        for _, m, mem in items:
            win.append((m, ex.submit(read_npz, tf.extractfile(mem).read())))
            if len(win) >= 2 * a.threads: flush_one(win)
        while win: flush_one(win)
    for arr in (feats, y2, mask): arr.flush()
    log(f"cache written, {len(ev)} songs ({time.time() - t0:.0f}s)")
    assert len(ev) == len(order)
    songs = []
    for m, r in sorted(ok.items()):
        s = {"md5": m, "start": start.get(m, -1), "len": int(r["frames"]), "split": split[m], "origin": r["origin"], "key": r["key"],
             "artist": r.get("artist"), "name": r.get("name"), "charter": r.get("charter"), "groupId": r.get("groupId"),
             "sync_offset": float(r["sync"]["offset"]), "shift": float(r["sync"]["offset"]) - bias}
        if m in ev: s["n_notes"] = int(len(ev[m][0])); s["n_kick2x"] = int(len(ev[m][2]))
        if m in reason: s["dup_reason"] = reason[m]
        songs.append(s)
    json.dump(songs, open(out / "songs.json", "w"))
    cached = [s for s in songs if s["start"] >= 0]
    to, po, oo, ko, ko_o = [], [], [0], [], [0]
    for s in cached:
        t, p, k = ev[s["md5"]]; to.append(t); po.append(p); ko.append(k); oo.append(oo[-1] + len(t)); ko_o.append(ko_o[-1] + len(k))
    np.savez(out / "events_all.npz", times=np.concatenate(to), pads=np.concatenate(po).astype(np.int8), offs=np.array(oo), k2=np.concatenate(ko), k2offs=np.array(ko_o),
             md5=np.array([s["md5"] for s in cached]))
    R = {}
    for s in cached:
        if s["split"] in ("val31", "val200", "tune60"):
            t, p, k = ev[s["md5"]]; R[s["md5"] + "_t"] = t; R[s["md5"] + "_p"] = p.astype(np.int8); R[s["md5"] + "_k"] = k
    np.savez_compressed(out / "eval_refs.npz", **R)
    json.dump({sp: [s["md5"] for s in cached if s["split"] == sp] for sp in ("val31", "val200", "tune60")}, open(out / "eval_refs.json", "w"))
    cnt = {}
    for s in songs: cnt.setdefault(s["split"], {}).setdefault(s["origin"], 0); cnt[s["split"]][s["origin"]] += 1
    rep = {**stats, "duplicate_md5_across_indices": dups, "counts_split_x_origin": cnt, "n_ok": len(ok), "n_cached_songs": len(cached), "n_frames": N,
           "dropped_dup": sum(1 for s in songs if s["split"] == "dropped_dup"), "dropped_dup_reasons": {k: list(reason.values()).count(k) for k in set(reason.values())},
           "unique_keys_train": len({s["key"] for s in songs if s["split"] == "train"}), "n_train": cnt.get("train", {}),
           "bias": bias, "bias_override": a.bias is not None, "seed": a.seed, "val31_md5": [s["md5"] for s in songs if s["split"] == "val31"],
           "val200_md5": [s["md5"] for s in songs if s["split"] == "val200"], "tune60_md5": [s["md5"] for s in songs if s["split"] == "tune60"],
           "key_function": "norm(artist)|norm(name); see build_cache_cloud.py docstring"}
    json.dump(rep, open(out / "split_report.json", "w"), indent=1)
    json.dump({"bias": bias, "n_frames": N, "n_songs": len(cached), "args": vars(a), "numpy": np.__version__, "seconds": time.time() - t0, "frames_mismatch": MISMATCH}, open(out / "meta.json", "w"), indent=1)
    (out / "CACHE_OK").write_text("ok\n")
    log("split counts " + json.dumps(cnt) + f" dropped_dup {rep['dropped_dup']}")
    bucket = os.environ.get("CACHE_BUCKET")
    if bucket:
        import boto3
        from boto3.s3.transfer import TransferConfig
        pre = os.environ.get("CACHE_PREFIX", "cache7k").strip("/"); s3 = boto3.client("s3")
        cfg = TransferConfig(multipart_threshold=64 * 2**20, multipart_chunksize=128 * 2**20, max_concurrency=16)
        for f in sorted(out.iterdir()):
            if f.name == "CACHE_OK": continue
            for att in range(4):
                try: s3.upload_file(str(f), bucket, f"{pre}/{f.name}", Config=cfg); break
                except Exception as e:
                    log(f"upload {f.name} attempt {att} failed: {e!r}")
                    if att == 3: raise
                    time.sleep(10 * (att + 1))
            log(f"uploaded {f.name} ({f.stat().st_size / 1e9:.2f} GB)")
        s3.upload_file(str(out / "CACHE_OK"), bucket, f"{pre}/CACHE_OK"); log(f"uploaded to s3://{bucket}/{pre}/")
    log(f"DONE {time.time() - t0:.0f}s")


MISMATCH = []
def _write(item, ok, start, feats, y2, mask, bias, ev):
    m, f = item; d = f.result(); r = ok[m]; T = int(d["feats"].shape[0])
    assert d["feats"].shape[1] == 84, f"{m}: feats {d['feats'].shape}"
    if T != int(r["frames"]):      # index disagrees with the npz: keep the layout (starts were planned from the index), pad/truncate, and record it
        print(f"WARN {m}: npz has {T} frames, index {r['frames']}", flush=True); MISMATCH.append(m)
        d["feats"] = np.concatenate([d["feats"], np.zeros((max(0, int(r["frames"]) - T), 84), d["feats"].dtype)])[:int(r["frames"])]; T = int(r["frames"])
    sh = float(r["sync"]["offset"]) - bias
    t = d["expert_times"] + sh; p = d["expert_pads"].astype(np.int8); k = d.get("kick2x", np.zeros(0)) + sh
    y, mk = frame_targets(t, p, k, T); o = start[m]
    feats[o:o + T] = d["feats"]; y2[o:o + T] = np.round(y * 2).astype(np.uint8); mask[o:o + T] = mk.astype(np.uint8)
    ev[m] = (t, p, k)


if __name__ == "__main__":
    main()
