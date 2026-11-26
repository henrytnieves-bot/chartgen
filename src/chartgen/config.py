"""Paths and global constants."""

from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CHARTGEN_DATA", "/Volumes/maxone/chartgen"))

MANIFEST = DATA_ROOT / "manifest.jsonl"  # one enchor search result per line
RAW_DIR = DATA_ROOT / "raw"  # downloaded .sng packages, kept to avoid re-downloading
PROCESSED_DIR = DATA_ROOT / "processed"  # per-chart training examples (.npz) + stems
CHECKPOINT_DIR = DATA_ROOT / "checkpoints"
LOG_DIR = DATA_ROOT / "logs"

SAMPLE_RATE = 44100
FPS = 100  # model frame rate (ADTOF-compatible)
HOP = SAMPLE_RATE // FPS  # 441


def ensure_dirs() -> None:
    for d in (DATA_ROOT, RAW_DIR, PROCESSED_DIR, CHECKPOINT_DIR, LOG_DIR):
        d.mkdir(parents=True, exist_ok=True)
