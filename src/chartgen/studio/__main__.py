"""Chart Studio web app.   .venv/bin/python -m chartgen.studio [--port 8765] [--host ADDR ...]

Serves a one-page GUI to tune a song's chart (per-drum confidence thresholds, overall sensitivity, ghost snares, hi-hat/ride color,
cleanup stages) with a live preview, and to send the result to Clone Hero. Binds to localhost and, if available, this machine's
Tailscale address only (no auth: reachable from the user's own tailnet devices, not the open network).
"""

from __future__ import annotations

import argparse
import json
import queue
import re
import subprocess
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs  # noqa: F401

import numpy as np

from . import core

HERE = Path(__file__).resolve().parent
MAX_UPLOAD = 300 * 1024 * 1024

jobs: dict[str, dict] = {}  # sid -> {"state": queued|running|done|error, "msg": str}
ALLOWED_HOSTS: set[str] = {"127.0.0.1", "localhost"}  # + this machine's Tailscale IP / names (main())
jobq: "queue.Queue[str]" = queue.Queue()


def worker():
    while True:
        sid = jobq.get()
        src = core.list_audio().get(sid)
        if src is None:
            jobs[sid] = {"state": "error", "msg": "file not found"}
            continue
        jobs[sid] = {"state": "running", "msg": "starting"}
        try:
            core.prepare(sid, src, progress=lambda m: jobs[sid].update(msg=m))
            jobs[sid] = {"state": "done", "msg": "ready"}
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            jobs[sid] = {"state": "error", "msg": f"{type(e).__name__}: {e}"[:600]}


def song_list():
    out = []
    for sid, p in core.list_audio().items():
        prepared = core.is_prepared(sid)
        meta = core.song_meta(sid)
        j = dict(jobs.get(sid, {}))
        out.append({"id": sid, "file": p.name, "prepared": prepared, "job": j, "artist": meta["artist"], "title": meta["title"]})
    return out


class H(BaseHTTPRequestHandler):
    server_version = "ChartStudio/1"

    def log_message(self, fmt, *args):
        if not self.path.startswith(("/api/render", "/api/jobs", "/api/songs", "/api/audio")):
            super().log_message(fmt, *args)

    # -- helpers
    def _send(self, code, body: bytes, ctype="application/json", extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode())

    def _body(self, limit=4 * 1024 * 1024) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > limit:
            raise ValueError("body too large")
        return self.rfile.read(n) if n else b""

    def _sid(self, part: str) -> str:
        sid = unquote(part)
        if sid not in core.list_audio():
            raise KeyError(sid)
        return sid

    def _host_ok(self) -> bool:
        """Blocks DNS-rebinding: only answer requests addressed to this machine by a known name."""
        h = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]").lower()
        return h in ALLOWED_HOSTS

    # -- routes
    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._host_ok():
            return self._json({"error": "bad host"}, 403)
        try:
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            if not parts:
                return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
            if parts[:2] == ["api", "songs"]:
                return self._json(song_list())
            if parts[:2] == ["api", "jobs"]:
                return self._json(dict(jobs))
            if parts[:2] == ["api", "song"] and len(parts) == 3:
                sid = self._sid(parts[2])
                if not core.is_prepared(sid):
                    return self._json({"error": "not prepared"}, 409)
                s = core.get_song(sid)
                params = core.clean_params(core.load_saved(sid).get("params"))
                return self._json({"id": sid, "duration": s.info["duration"], "frames": int(len(s.probs)), "fps": 100,
                                   "beats": [round(float(x), 3) for x in s.grid.knot_times],
                                   "meta": core.song_meta(sid), "params": params, "defaults": core.default_params(),
                                   "pads": core.PADS, "labels": core.PAD_LABEL, "toggles": core.TOGGLES})
            if parts[:2] == ["api", "probs"] and len(parts) == 3:
                s = core.get_song(self._sid(parts[2]))
                return self._send(200, np.ascontiguousarray(s.probs, "<f4").tobytes(), "application/octet-stream")
            if parts[:2] == ["api", "audio"] and len(parts) == 3:
                return self._audio(core.list_audio()[self._sid(parts[2])])
            return self._json({"error": "not found"}, 404)
        except KeyError:
            return self._json({"error": "unknown song"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _audio(self, path: Path):
        size = path.stat().st_size
        ctype = {".mp3": "audio/mpeg", ".wav": "audio/wav", ".flac": "audio/flac", ".ogg": "audio/ogg", ".m4a": "audio/mp4",
                 ".aac": "audio/aac", ".opus": "audio/ogg"}.get(path.suffix.lower(), "application/octet-stream")
        rng = self.headers.get("Range")
        a, b = 0, size - 1
        m = re.match(r"bytes=(\d*)-(\d*)", rng or "")
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                a = int(m.group(1))
                b = int(m.group(2)) if m.group(2) else size - 1
            else:
                a = max(0, size - int(m.group(2)))
            b = min(b, size - 1)
            if a > b:
                return self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
        with open(path, "rb") as f:
            f.seek(a)
            data = f.read(b - a + 1)
        extra = {"Accept-Ranges": "bytes"}
        if m and (m.group(1) or m.group(2)):
            extra["Content-Range"] = f"bytes {a}-{b}/{size}"
            return self._send(206, data, ctype, extra)
        return self._send(200, data, ctype, extra)

    def do_POST(self):
        if not self._host_ok() or self.headers.get("X-Studio") != "1":
            # the page sends X-Studio: 1; other web pages cannot add custom headers to a cross-site request without a CORS
            # preflight, which this server never approves
            return self._json({"error": "forbidden"}, 403)
        try:
            u = urlparse(self.path)
            parts = [p for p in u.path.split("/") if p]
            if parts[:2] == ["api", "upload"]:
                name = Path(parse_qs(u.query).get("name", [""])[0]).name
                name = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", name).strip(" .")
                if not name or Path(name).suffix.lower() not in core.AUDIO_EXT:
                    return self._json({"error": "send an audio file (mp3, wav, flac, ogg, m4a)"}, 400)
                try:
                    n = int(self.headers.get("Content-Length") or 0)
                except ValueError:
                    n = 0
                if n <= 0:
                    return self._json({"error": "empty upload"}, 411)
                if n > MAX_UPLOAD:
                    return self._json({"error": "file too large (max 300 MB)"}, 413)
                dst = core.SONGS_DIR / name
                sid = core.song_id(dst)
                if dst.exists() or sid in core.list_audio():
                    return self._json({"error": f"a song named “{name}” is already in the list"}, 409)
                tmp = core.SONGS_DIR / f".upload-{threading.get_ident()}{dst.suffix}"
                left = n
                with open(tmp, "wb") as f:
                    while left > 0:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            break
                        f.write(chunk)
                        left -= len(chunk)
                dur = probe_duration(tmp) if left == 0 else None
                if dur is None or dur < 5 or dur > 30 * 60:
                    tmp.unlink(missing_ok=True)
                    return self._json({"error": "that file doesn't decode as a song (5 s to 30 min of audio)"}, 400)
                tmp.rename(dst)
                if not core.is_prepared(sid) and jobs.get(sid, {}).get("state") not in ("queued", "running"):
                    jobs[sid] = {"state": "queued", "msg": "waiting"}
                    jobq.put(sid)
                return self._json({"id": sid, "file": name})
            if parts[:2] == ["api", "prepare"] and len(parts) == 3:
                sid = self._sid(parts[2])
                if core.is_prepared(sid):
                    return self._json({"state": "done"})
                if jobs.get(sid, {}).get("state") not in ("queued", "running"):
                    jobs[sid] = {"state": "queued", "msg": "waiting"}
                    jobq.put(sid)
                return self._json(jobs[sid])
            if parts[:2] == ["api", "render"] and len(parts) == 3:
                sid = self._sid(parts[2])
                params = json.loads(self._body() or b"{}")
                s = core.get_song(sid)
                if not isinstance(params, dict):
                    raise ValueError("params must be a JSON object")
                notes, ctx, info = core.render(s, params)
                res = core.summary(notes, ctx, s)
                res["thresholds"] = info["thresholds"]
                return self._json(res)
            if parts[:2] == ["api", "export"] and len(parts) == 3:
                sid = self._sid(parts[2])
                body = json.loads(self._body() or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                return self._json(core.export(sid, body.get("params") or {}, body.get("meta") or {}, send=body.get("send") is not False))
            if parts[:2] == ["api", "save"] and len(parts) == 3:
                sid = self._sid(parts[2])
                body = json.loads(self._body() or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be a JSON object")
                core.save_settings(sid, body.get("params") or {}, body.get("meta") or {})
                return self._json({"ok": True})
            return self._json({"error": "not found"}, 404)
        except KeyError:
            return self._json({"error": "unknown song"}, 404)
        except (ValueError, TypeError) as e:  # bad JSON / params
            return self._json({"error": f"bad request: {e}"}, 400)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)


def probe_duration(path: Path) -> float | None:
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
                           capture_output=True, text=True, timeout=30)
        return float(r.stdout.strip()) if r.returncode == 0 and r.stdout.strip() else None
    except Exception:  # noqa: BLE001
        return None


def tailscale_names() -> set[str]:
    try:
        r = subprocess.run(["tailscale", "status", "--json"], capture_output=True, text=True, timeout=5)
        me = json.loads(r.stdout)["Self"]
        dns = me.get("DNSName", "").rstrip(".").lower()
        return {x for x in (dns, dns.split(".")[0], *me.get("TailscaleIPs", [])) if x}
    except Exception:  # noqa: BLE001
        return set()


def tailscale_ip() -> str | None:
    for exe in ("tailscale", "/opt/homebrew/bin/tailscale", "/Applications/Tailscale.app/Contents/MacOS/Tailscale"):
        try:
            r = subprocess.run([exe, "ip", "-4"], capture_output=True, text=True, timeout=5)
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.split()[0]
        except Exception:  # noqa: BLE001
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", action="append", help="address to bind (default: 127.0.0.1 and the Tailscale IPv4)")
    a = ap.parse_args()
    hosts = a.host or ["127.0.0.1"] + ([ip] if (ip := tailscale_ip()) else [])
    ALLOWED_HOSTS.update(tailscale_names(), hosts)
    print("accepting Host:", sorted(ALLOWED_HOSTS), flush=True)
    core.CACHE.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=worker, daemon=True).start()
    servers = [ThreadingHTTPServer((h, a.port), H) for h in hosts]
    for s in servers[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    print("Chart Studio on " + ", ".join(f"http://{h}:{a.port}" for h in hosts), flush=True)
    servers[0].serve_forever()


if __name__ == "__main__":
    main()
