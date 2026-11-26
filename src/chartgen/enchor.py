"""Polite, resumable crawler for Chorus Encore (enchor.us) pro-drums charts.

Endpoints are the ones used by the open-source Bridge client
(github.com/Geomitron/Bridge): POST https://api.enchor.us/search/advanced and
GET https://files.enchor.us/<md5>[_novideo].sng.

Everything downloaded is kept local for model training and is never redistributed.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Iterator

import requests

from . import config

API = "https://api.enchor.us"
FILES = "https://files.enchor.us"
UA = "chartgen-research/0.1 (personal non-commercial dataset; rate-limited)"
PER_PAGE = 25  # same page size the official client uses


def _text_filter() -> dict:
    return {"value": "", "exact": False, "exclude": False}


def advanced_query(page: int, drums_reviewed: bool, modified_after: str | None = None) -> dict:
    q = {
        "per_page": PER_PAGE,
        "page": page,
        "instrument": "drums",
        "difficulty": "expert",
        "drumType": "fourLanePro",
        "drumsReviewed": drums_reviewed,
        "sort": {"type": "modifiedTime", "direction": "asc"},
        "source": "bridge",
        "minLength": None, "maxLength": None,
        "minIntensity": None, "maxIntensity": None,
        "minAverageNPS": None, "maxAverageNPS": None,
        "minMaxNPS": None, "maxMaxNPS": None,
        "modifiedAfter": modified_after,
        "hash": None,
        "hasSoloSections": None, "hasForcedNotes": None, "hasOpenNotes": None,
        "hasTapNotes": None, "hasLyrics": None, "hasVocals": None,
        "hasRollLanes": None, "has2xKick": None, "hasIssues": None,
        "hasVideoBackground": None, "modchart": None,
    }
    for k in ("name", "artist", "album", "genre", "year", "charter"):
        q[k] = _text_filter()
    return q


class Client:
    def __init__(self, delay: float = 1.5):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.delay = delay
        self._last = 0.0

    def _wait(self) -> None:
        dt = time.monotonic() - self._last
        jitter = random.uniform(0, self.delay * 0.3)
        if dt < self.delay + jitter:
            time.sleep(self.delay + jitter - dt)
        self._last = time.monotonic()

    def _request(self, method: str, url: str, **kw) -> requests.Response:
        backoff = 5.0
        for attempt in range(8):
            self._wait()
            try:
                r = self.s.request(method, url, timeout=60, **kw)
            except requests.RequestException:
                r = None
            if r is not None and 200 <= r.status_code < 300:
                return r
            if r is not None and r.status_code in (400, 403, 404):
                r.raise_for_status()
            # 429 / 5xx / network: back off hard, honouring Retry-After.
            wait = backoff
            if r is not None and r.headers.get("Retry-After", "").isdigit():
                wait = max(wait, float(r.headers["Retry-After"]))
            time.sleep(wait)
            backoff = min(backoff * 2, 300)
        raise RuntimeError(f"giving up on {url}")

    def search_pages(self, drums_reviewed: bool, start_page: int = 1) -> Iterator[tuple[int, dict]]:
        page = start_page
        while True:
            r = self._request("POST", f"{API}/search/advanced", json=advanced_query(page, drums_reviewed))
            d = r.json()
            yield page, d
            if page * PER_PAGE >= d.get("found", 0) or not d.get("data"):
                return
            page += 1

    def download_sng(self, chart: dict, dest: Path) -> Path:
        name = chart["md5"] + ("_novideo" if chart.get("hasVideoBackground") else "")
        r = self._request("GET", f"{FILES}/{name}.sng", stream=True)
        tmp = dest.with_suffix(".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        with open(tmp, "rb") as f:
            if f.read(6) != b"SNGPKG":
                tmp.unlink()
                raise ValueError(f"{name}: response is not an .sng package")
        tmp.rename(dest)
        return dest


def crawl_manifest(drums_reviewed: bool = True, delay: float = 1.5, log=print) -> int:
    """Page through the search API and append results to manifest.jsonl (resumable)."""
    config.ensure_dirs()
    state_path = config.DATA_ROOT / f"manifest_state_{'reviewed' if drums_reviewed else 'all'}.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"page": 1}
    seen = {json.loads(l)["chartId"] for l in config.MANIFEST.open()} if config.MANIFEST.exists() else set()
    client = Client(delay=delay)
    added = 0
    with config.MANIFEST.open("a") as out:
        for page, d in client.search_pages(drums_reviewed, start_page=state["page"]):
            for c in d.get("data", []):
                if c["chartId"] in seen:
                    continue
                c["_drumsReviewed"] = drums_reviewed
                out.write(json.dumps(c) + "\n")
                seen.add(c["chartId"])
                added += 1
            out.flush()
            state_path.write_text(json.dumps({"page": page + 1}))
            log(f"page {page}: {len(seen)} charts in manifest (found={d.get('found')})")
    return added


def load_manifest() -> list[dict]:
    if not config.MANIFEST.exists():
        return []
    return [json.loads(l) for l in config.MANIFEST.open()]


def _expert_drum_notes(c: dict) -> int:
    for n in (c.get("notesData") or {}).get("noteCounts", []):
        if n["instrument"] == "drums" and n["difficulty"] == "expert":
            return n["count"]
    return 0


def select_charts(charts: list[dict], one_per_song: bool = True, min_notes: int = 150) -> list[dict]:
    """Pick the latest version of each chart, optionally one chart per song.

    Choosing one chart per song (groupId) keeps a song from being over-weighted and
    lets the train/val split be done by song without leakage.
    """
    latest: dict[int, dict] = {}
    for c in charts:
        if _expert_drum_notes(c) < min_notes:
            continue
        if c.get("modchart"):
            continue
        k = c["versionGroupId"]
        if k not in latest or c["modifiedTime"] > latest[k]["modifiedTime"]:
            latest[k] = c
    picked = list(latest.values())
    if one_per_song:
        best: dict[int, dict] = {}
        for c in picked:
            g = c["groupId"]
            score = (c.get("_drumsReviewed", False), c["modifiedTime"])
            if g not in best or score > (best[g].get("_drumsReviewed", False), best[g]["modifiedTime"]):
                best[g] = c
        picked = list(best.values())
    return sorted(picked, key=lambda c: c["chartId"])


def download_all(limit: int | None = None, delay: float = 2.0, one_per_song: bool = True, log=print) -> int:
    config.ensure_dirs()
    charts = select_charts(load_manifest(), one_per_song=one_per_song)
    if limit:
        charts = charts[:limit]
    client = Client(delay=delay)
    n = 0
    for i, c in enumerate(charts):
        dest = config.RAW_DIR / f"{c['md5']}.sng"
        if dest.exists():
            continue
        try:
            client.download_sng(c, dest)
            n += 1
            log(f"[{i + 1}/{len(charts)}] {c.get('artist')} - {c.get('name')} ({dest.stat().st_size / 1e6:.1f} MB)")
        except Exception as e:  # keep going; failures are logged and retried next run
            log(f"[{i + 1}/{len(charts)}] FAILED {c['md5']}: {e}")
    return n
