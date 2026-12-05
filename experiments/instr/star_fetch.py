"""STAR Drums (Zenodo 15690078) selective fetcher: reads the split-zip over HTTP range requests.

Subcommands (run from repo root: uv run python experiments/instr/star_fetch.py <cmd> ...):
  index                      read zip64 central directory (ranged GETs, ~MBs) -> star/index.json
  summary                    layout / counts / sizes per split and kind from index.json
  fetch  --split S [--source ismir04|mtg-jamendo] --kinds K [--tracks FILE (song or item ids) | --sample N_SONGS --seed X] [--max-gb G] [--dry-run]
  manifest                   rescan files on disk -> star/manifest.json
  licence                    extract licence/readme-ish small files into star/meta/
No whole part is ever stored; no concatenation. Resumable: finished members (size+CRC32 verified)
are skipped; a temp download is kept under star/.tmp and discarded on failure.
"""
import argparse, http.client, io, json, os, random, re, struct, sys, time, threading, zlib, urllib.request, urllib.error
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

REC = "15690078"
BASE = f"https://zenodo.org/api/records/{REC}/files/"
PARTS = ["STAR_Drums_full.zip.part-" + s for s in ("aa", "ab", "ac", "ad", "ae", "af")]
PART_SIZES = [32212254720] * 5 + [20066733472]
TOTAL = sum(PART_SIZES)
ROOT = "/Volumes/maxone/chartgen/instruments/star"
UA = "research-client/1.0"
_lock = threading.Lock()
STATS = {"bytes": 0, "requests": 0, "secs": 0.0, "n429": 0}


def _spans(lo, hi):
    """logical [lo,hi) -> [(part_idx, off_lo, off_hi)]"""
    out, base = [], 0
    for i, sz in enumerate(PART_SIZES):
        a, b = max(lo, base), min(hi, base + sz)
        if a < b:
            out.append((i, a - base, b - base))
        base += sz
    return out


def _open(part, a, b, tries=8):
    """ranged GET [a,b) of a part, with backoff on 429/503/5xx"""
    for t in range(tries):
        req = urllib.request.Request(BASE + PARTS[part] + "/content",
                                     headers={"Range": f"bytes={a}-{b-1}", "User-Agent": UA})
        try:
            r = urllib.request.urlopen(req, timeout=60)
            if r.status != 206:
                raise RuntimeError(f"server ignored Range (status {r.status})")
            with _lock:
                STATS["requests"] += 1
            return r
        except urllib.error.HTTPError as e:
            if e.code in (429, 503, 502, 504):
                wait = float(e.headers.get("Retry-After") or 2 ** t * 5)
                with _lock:
                    STATS["n429"] += 1
                print(f"  HTTP {e.code}, sleeping {wait:.0f}s", file=sys.stderr)
                time.sleep(min(wait + 1, 120))
            else:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 ** t)
    raise RuntimeError("too many retries")


def read_range(lo, hi):
    """bytes for a (small) logical range, in memory"""
    buf = bytearray()
    for p, a, b in _spans(lo, hi):
        t0 = time.time()
        with _open(p, a, b) as r:
            while True:
                c = r.read(1 << 20)
                if not c:
                    break
                buf += c
        with _lock:
            STATS["bytes"] += b - a; STATS["secs"] += time.time() - t0
    return bytes(buf)


def download_range(lo, hi, path, progress=None):
    """stream logical [lo,hi) to a file, never in RAM; resumes from the bytes already on disk and
    re-requests if the connection ended early (verified by final size)"""
    for attempt in range(10):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have > hi - lo:
            have = 0
        if have == hi - lo:
            return
        with open(path, "ab" if have else "wb") as f:
            f.truncate(have)
            for p, a, b in _spans(lo + have, hi):
                t0 = time.time()
                try:
                    with _open(p, a, b) as r:
                        while True:
                            c = r.read(1 << 20)
                            if not c:
                                break
                            f.write(c)
                            with _lock:
                                STATS["bytes"] += len(c)
                except (OSError, http.client.HTTPException) as e:
                    print("  stream error, resuming:", type(e).__name__, file=sys.stderr)
                with _lock:
                    STATS["secs"] += time.time() - t0
                f.flush()
        time.sleep(2)
    raise IOError("download incomplete: " + path)


class RangeFile(io.RawIOBase):
    """read-only seekable virtual file over the concatenated parts (for zipfile / central directory)"""
    def __init__(self, chunk=4 << 20):
        self.pos, self.chunk, self.cache = 0, chunk, (0, b"")
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else TOTAL + off
        return self.pos
    def read(self, n=-1):
        if n < 0:
            n = TOTAL - self.pos
        n = min(n, TOTAL - self.pos)
        if n <= 0:
            return b""
        s, d = self.cache
        if not (s <= self.pos and self.pos + n <= s + len(d)):
            lo = self.pos; hi = min(TOTAL, max(lo + n, lo + self.chunk))
            if lo + n > TOTAL - self.chunk:           # near the end: grab the tail backwards-friendly
                lo = max(0, min(lo, TOTAL - self.chunk)); hi = TOTAL
            self.cache = (lo, read_range(lo, hi)); s, d = self.cache
        out = d[self.pos - s:self.pos - s + n]
        self.pos += n
        return out
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)


KIND_DIRS = {"annotation": "annotation", "midi": "midi", "audio/mix": "mix", "audio/re_synthesized_drum": "drums",
             "audio/non_drum": "nondrum", "audio/original_drum": "orig_drum", "audio/original_mix": "orig_mix"}
# kinds: annotation (hit list txt), midi, mix (full mix = real accompaniment + re-synthesised drums),
#        drums (re-synthesised drum stem = exact annotation render), nondrum (real accompaniment stem),
#        orig_drum (Demucs drum stem of the ORIGINAL recording), orig_mix (original recording)


def kind_of(name):
    if name.endswith("/"): return "dir"
    if "/scripts/" in name: return "script"
    m = re.search(r"/data/(?:training/[^/]+|validation|test)/(.+)/[^/]+$", name)
    if m and m.group(1) in KIND_DIRS: return KIND_DIRS[m.group(1)]
    if "/LICENSE/" in name or "thirdParty" in name or name.endswith("README.txt"): return "meta"
    return "other"


def build_index(path=os.path.join(ROOT, "index.json")):
    import zipfile
    t0 = time.time()
    zf = zipfile.ZipFile(RangeFile(chunk=16 << 20))
    ents = [dict(n=i.filename, off=i.header_offset, cs=i.compress_size, us=i.file_size,
                 m=i.compress_type, crc=i.CRC) for i in zf.infolist()]
    os.makedirs(ROOT, exist_ok=True)
    json.dump(ents, open(path, "w"))
    print(f"{len(ents)} entries, {STATS['bytes']/1e6:.1f} MB read in {STATS['requests']} requests, {time.time()-t0:.1f}s")
    return ents


def load_index():
    p = os.path.join(ROOT, "index.json")
    return json.load(open(p)) if os.path.exists(p) else build_index(p)


def local_header_len(buf, off):
    sig, = struct.unpack_from("<I", buf, off)
    assert sig == 0x04034b50, "bad local header"
    nl, el = struct.unpack_from("<HH", buf, off + 26)
    return 30 + nl + el


def extract_group(grp, outdir, tmpdir):
    """grp: entries sorted by offset, close together. One streamed ranged download, then carve members out."""
    lo = grp[0]["off"]
    hi = grp[-1]["off"] + 30 + 1024 + 65536 * 0 + grp[-1]["cs"]  # + header slack, trimmed below
    hi = min(hi + 1024, TOTAL)
    tmp = os.path.join(tmpdir, f"grp_{lo}.bin")
    download_range(lo, hi, tmp)
    with open(tmp, "rb") as f:
        for e in grp:
            f.seek(e["off"] - lo)
            hdr = f.read(30 + 2048)
            hl = local_header_len(hdr, 0)
            f.seek(e["off"] - lo + hl)
            dst = os.path.join(outdir, e["n"])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            part = dst + ".part"
            crc, left = 0, e["cs"]
            dec = zlib.decompressobj(-15) if e["m"] == 8 else None
            with open(part, "wb") as o:
                while left:
                    c = f.read(min(left, 1 << 22)); left -= len(c)
                    if not c: raise IOError("short read")
                    c = dec.decompress(c) if dec else c
                    crc = zlib.crc32(c, crc); o.write(c)
                if dec:
                    c = dec.flush(); crc = zlib.crc32(c, crc); o.write(c)
            if crc != e["crc"] or os.path.getsize(part) != e["us"]:
                os.remove(part); raise IOError("CRC mismatch " + e["n"])
            os.replace(part, dst)
    os.remove(tmp)


def done(e, outdir):
    p = os.path.join(outdir, e["n"])
    return os.path.exists(p) and os.path.getsize(p) == e["us"]   # written atomically after CRC check


def group_entries(ents, max_gap=2 << 20, max_span=1 << 30):
    ents = sorted(ents, key=lambda e: e["off"]); groups = []
    for e in ents:
        if groups and e["off"] - (groups[-1][-1]["off"] + groups[-1][-1]["cs"]) <= max_gap \
                and e["off"] + e["cs"] - groups[-1][0]["off"] <= max_span:
            groups[-1].append(e)
        else:
            groups.append([e])
    return groups


def parse(name):
    """-> (split, source, kind). split in training/validation/test; source = ismir04 / mtg-jamendo / '-' """
    m = re.search(r"/data/(training|validation|test)/(?:(ismir04|mtg-jamendo)/)?", name)
    return (m.group(1), m.group(2) or "-", kind_of(name)) if m else (None, None, kind_of(name))


def song_of(name):
    """song id (shared by all kit renderings and by the original/non_drum stems)"""
    s = os.path.splitext(os.path.basename(name))[0]
    s = re.sub(r"_(original_drum|original_mix|non_drum)$", "", s)
    return re.sub(r"_(mix|re_synth_drum)_.+$", "", s)


def item_of(name):
    """item id = song + kit (None for song-level stems)"""
    s = os.path.splitext(os.path.basename(name))[0]
    return None if re.search(r"_(original_drum|original_mix|non_drum)$", s) else s.replace("_re_synth_drum_", "_mix_")


def select(ents, split, kinds, tracks=None, sample=None, seed=0, source=None):
    rows = [(parse(e["n"]), e) for e in ents if not e["n"].endswith("/")]
    rows = [(p, e) for p, e in rows if p[2] in kinds and (split in (None, "all") or p[0] == split)
            and (not source or p[1] == source)]
    if tracks:
        wanted = set(open(tracks).read().split())
        rows = [(p, e) for p, e in rows if song_of(e["n"]) in wanted or item_of(e["n"]) in wanted]
    if sample:
        songs = sorted({song_of(e["n"]) for p, e in rows})
        random.Random(seed).shuffle(songs); keep = set(songs[:sample])
        rows = [(p, e) for p, e in rows if song_of(e["n"]) in keep]
    return [e for p, e in rows]


def manifest():
    ents = {e["n"]: e for e in load_index()}
    out = {}
    for dp, _, fs in os.walk(os.path.join(ROOT, "STAR_publication")):
        for f in fs:
            p = os.path.join(dp, f); rel = os.path.relpath(p, ROOT)
            if f.endswith(".part") or rel not in ents: continue
            e = ents[rel]
            out[rel] = dict(size=os.path.getsize(p), ok=os.path.getsize(p) == e["us"], kind=kind_of(rel))
    json.dump(out, open(os.path.join(ROOT, "manifest.json"), "w"), indent=0)
    c = Counter(v["kind"] for v in out.values()); s = defaultdict(int)
    for v in out.values(): s[v["kind"]] += v["size"]
    print(len(out), "files present;", {k: (c[k], round(s[k] / 1e9, 3)) for k in c})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--split", default="all")
    ap.add_argument("--kinds", default="annotation,mix,drums")
    ap.add_argument("--source"); ap.add_argument("--tracks"); ap.add_argument("--sample", type=int); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-gb", type=float, default=15); ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "index": build_index(); return
    if a.cmd == "manifest": manifest(); return
    ents = load_index()
    if a.cmd == "summary":
        c = defaultdict(lambda: [0, 0])
        for e in ents:
            s, t, k = parse(e["n"]); c[(s, t, k)][0] += 1; c[(s, t, k)][1] += e["us"]
        for k, v in sorted(c.items(), key=str): print(k, v[0], f"{v[1]/1e9:.2f} GB")
        return
    if a.cmd == "fetch":
        sel = select(ents, a.split, set(a.kinds.split(",")), a.tracks, a.sample, a.seed, a.source)
        todo = [e for e in sel if not done(e, ROOT)]
        gb = sum(e["cs"] for e in todo) / 1e9
        groups = group_entries(todo)
        span = sum(g[-1]["off"] + g[-1]["cs"] - g[0]["off"] for g in groups) / 1e9
        print(f"selected {len(sel)} members, {len(todo)} missing, {gb:.2f} GB payload, {len(groups)} requests-groups, {span:.2f} GB on the wire")
        if a.dry_run: return
        if span > a.max_gb: sys.exit(f"wire size {span:.1f} GB > --max-gb {a.max_gb}")
        tmp = os.path.join(ROOT, ".tmp"); os.makedirs(tmp, exist_ok=True)
        t0 = time.time(); n = [0]
        def work(g):
            extract_group(g, ROOT, tmp); n[0] += 1
            if n[0] % 10 == 0:
                print(f"{n[0]}/{len(groups)} groups  {STATS['bytes']/1e9:.2f} GB  {STATS['bytes']/(time.time()-t0)/1e6:.1f} MB/s", flush=True)
        with ThreadPoolExecutor(min(a.workers, 4)) as ex: list(ex.map(work, groups))
        print(f"done {STATS['bytes']/1e9:.2f} GB in {time.time()-t0:.0f}s ({STATS['bytes']/(time.time()-t0)/1e6:.1f} MB/s), 429s={STATS['n429']}")
        manifest()
    if a.cmd == "licence":
        os.makedirs(os.path.join(ROOT, "meta"), exist_ok=True)
        for e in ents:
            if kind_of(e["n"]) in ("meta", "script"):
                if e["us"] < 5e6 and not done(e, ROOT):
                    tmp = os.path.join(ROOT, ".tmp"); os.makedirs(tmp, exist_ok=True); extract_group([e], ROOT, tmp); print("got", e["n"])

if __name__ == "__main__":
    main()
