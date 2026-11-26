"""Reader for the .sng container format (https://github.com/mdsitton/SngFileFormat)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"SNGPKG"


@dataclass
class SngFile:
    name: str
    offset: int
    length: int


class SngPackage:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._buf = self.path.read_bytes()
        b = self._buf
        if b[:6] != MAGIC:
            raise ValueError(f"{path}: not an SNGPKG file")
        (self.version,) = struct.unpack_from("<I", b, 6)
        self.xor_mask = np.frombuffer(b[10:26], dtype=np.uint8)
        pos = 26

        meta_len, meta_count = struct.unpack_from("<QQ", b, pos)
        pos += 16
        self.metadata: dict[str, str] = {}
        for _ in range(meta_count):
            (klen,) = struct.unpack_from("<i", b, pos)
            pos += 4
            key = b[pos : pos + klen].decode("utf-8", "replace")
            pos += klen
            (vlen,) = struct.unpack_from("<i", b, pos)
            pos += 4
            self.metadata[key] = b[pos : pos + vlen].decode("utf-8", "replace")
            pos += vlen

        _index_len, file_count = struct.unpack_from("<QQ", b, pos)
        pos += 16
        self.files: dict[str, SngFile] = {}
        for _ in range(file_count):
            nlen = b[pos]
            pos += 1
            name = b[pos : pos + nlen].decode("utf-8", "replace")
            pos += nlen
            length, offset = struct.unpack_from("<QQ", b, pos)
            pos += 16
            self.files[name] = SngFile(name, offset, length)

    def read(self, name: str) -> bytes:
        f = self.files[name]
        data = np.frombuffer(self._buf, dtype=np.uint8, count=f.length, offset=f.offset)
        idx = np.arange(f.length, dtype=np.uint32)
        key = self.xor_mask[idx % 16] ^ (idx & 0xFF).astype(np.uint8)
        return (data ^ key).tobytes()

    def find(self, *names: str) -> str | None:
        """Case-insensitive lookup of the first matching file name."""
        lower = {k.lower(): k for k in self.files}
        for n in names:
            if n.lower() in lower:
                return lower[n.lower()]
        return None

    def extract(self, out_dir: str | Path, only: set[str] | None = None) -> list[Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written = []
        for name in self.files:
            if only is not None and name not in only:
                continue
            safe = Path(name).name  # never write outside out_dir
            p = out / safe
            p.write_bytes(self.read(name))
            written.append(p)
        return written

    def song_ini(self) -> dict[str, str]:
        """In .sng packages the song.ini fields live in the metadata section."""
        return dict(self.metadata)
