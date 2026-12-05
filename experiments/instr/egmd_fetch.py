"""E-GMD selective fetch: ranged reading of the remote zip64 central directory,
resumable extraction of chosen members, manifest.

Usage:
  uv run python experiments/instr/egmd_fetch.py index            # cache central directory (index.json)
  uv run python experiments/instr/egmd_fetch.py get NAME [NAME..]  # members relative to e-gmd-v1.0.0/ (e.g. drummer1/eval_session/1_..wav)
  uv run python experiments/instr/egmd_fetch.py list-file FILE   # one member name per line
Every extracted file is recorded in manifest.jsonl (name, bytes, crc ok, time). Re-running skips files
that are already complete (size + CRC32 verified); partial downloads go to *.part and restart.
"""
import json, os, struct, sys, threading, time, zlib, zipfile
import requests

URL = "https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/e-gmd-v1.0.0.zip"
ROOT = os.environ.get("EGMD_DIR", "/Volumes/maxone/chartgen/instruments/egmd")
PREFIX = "e-gmd-v1.0.0/"
UA = {"User-Agent": "research-client/1.0"}
_s = requests.Session(); _s.headers.update(UA)


def _get(url, rng, tries=6):
    for k in range(tries):
        r = _s.get(url, headers={"Range": rng}, timeout=120)
        if r.status_code in (429, 503):
            time.sleep(2 ** k * 2); continue
        r.raise_for_status()
        if r.status_code != 206:
            raise RuntimeError("server ignored Range")
        return r.content
    raise RuntimeError("too many 429/503")


def remote_size():
    r = _s.head(URL, timeout=60); r.raise_for_status()
    return int(r.headers["Content-Length"])


def read_central_directory():
    size = remote_size()
    tail = _get(URL, f"bytes={size-65536}-{size-1}")
    i = tail.rfind(b"PK\x05\x06")
    n_ent, cd_size, cd_off = struct.unpack("<HII", tail[i + 10:i + 20])
    j = tail.rfind(b"PK\x06\x07")  # zip64 locator
    if j >= 0:
        z64_off = struct.unpack("<Q", tail[j + 8:j + 16])[0]
        rec = _get(URL, f"bytes={z64_off}-{z64_off+55}")
        assert rec[:4] == b"PK\x06\x06"
        n_ent, cd_size, cd_off = struct.unpack("<QQQ", rec[32:56])
    cd = _get(URL, f"bytes={cd_off}-{cd_off+cd_size-1}")
    out = {}; p = 0
    while p < len(cd):
        assert cd[p:p + 4] == b"PK\x01\x02", p
        (method, ) = struct.unpack("<H", cd[p + 10:p + 12])
        crc, csz, usz, nl, el, cl = struct.unpack("<IIIHHH", cd[p + 16:p + 34])
        off = struct.unpack("<I", cd[p + 42:p + 46])[0]
        name = cd[p + 46:p + 46 + nl].decode()
        ex = cd[p + 46 + nl:p + 46 + nl + el]
        q = 0
        while q < len(ex):
            hid, hl = struct.unpack("<HH", ex[q:q + 4]); d = ex[q + 4:q + 4 + hl]
            if hid == 1:  # zip64: only fields whose 32-bit value is 0xFFFFFFFF, in order usz, csz, off
                k = 0
                if usz == 0xFFFFFFFF: usz = struct.unpack("<Q", d[k:k + 8])[0]; k += 8
                if csz == 0xFFFFFFFF: csz = struct.unpack("<Q", d[k:k + 8])[0]; k += 8
                if off == 0xFFFFFFFF: off = struct.unpack("<Q", d[k:k + 8])[0]; k += 8
            q += 4 + hl
        out[name] = dict(method=method, crc=crc, csize=csz, usize=usz, off=off)
        p += 46 + nl + el + cl
    assert len(out) == n_ent, (len(out), n_ent)
    return out


def index(refresh=False):
    f = os.path.join(ROOT, "index.json")
    if os.path.exists(f) and not refresh:
        return json.load(open(f))
    idx = read_central_directory()
    json.dump(idx, open(f, "w"))
    return idx


def _manifest():
    f = os.path.join(ROOT, "manifest.jsonl"); done = {}
    if os.path.exists(f):
        for l in open(f):
            try: d = json.loads(l); done[d["name"]] = d
            except Exception: pass
    return f, done


_lock = threading.Lock()


def _fetch_one(n, e, mf, done, verbose):
    dst = os.path.join(ROOT, "files", n)
    if n in done and os.path.exists(dst) and os.path.getsize(dst) == e["usize"]:
        return 0
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    hdr = _get(URL, f"bytes={e['off']}-{e['off']+29}")
    assert hdr[:4] == b"PK\x03\x04"
    nl, el = struct.unpack("<HH", hdr[26:30])
    start = e["off"] + 30 + nl + el
    raw = _get(URL, f"bytes={start}-{start+e['csize']-1}") if e["csize"] else b""
    data = raw if e["method"] == 0 else zlib.decompress(raw, -15)
    if len(data) != e["usize"] or (zlib.crc32(data) & 0xFFFFFFFF) != e["crc"]:
        raise RuntimeError(f"CRC/size mismatch {n}")
    with open(dst + ".part", "wb") as f: f.write(data)
    os.replace(dst + ".part", dst)
    with _lock, open(mf, "a") as f:
        f.write(json.dumps(dict(name=n, bytes=e["usize"], cbytes=len(raw), crc_ok=True, t=time.time())) + "\n")
    if verbose: print("got", n, len(raw), flush=True)
    return len(raw)


def fetch(names, idx=None, verbose=False, workers=4):
    """Extract members (names relative to e-gmd-v1.0.0/) under ROOT/files/; at most 4 connections (host limit).
    Returns compressed bytes downloaded."""
    from concurrent.futures import ThreadPoolExecutor
    idx = idx or index(); mf, done = _manifest()
    with ThreadPoolExecutor(min(workers, 4)) as ex:
        return sum(ex.map(lambda n: _fetch_one(n, idx[PREFIX + n], mf, done, verbose), names))


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "index":
        idx = index(refresh=True); print(len(idx), "entries; total uncompressed GB", sum(v["usize"] for v in idx.values()) / 1e9)
    elif c == "get": fetch(sys.argv[2:])
    elif c == "list-file": fetch([l.strip() for l in open(sys.argv[2]) if l.strip()])
