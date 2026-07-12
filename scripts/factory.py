"""Shared utilities for the Gaao Training Factory.

Centralizes the acquisition manifest (provenance-as-code) — see `Manifest`
that must be consistent across every stage.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

# --- Repo paths ------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
DATASET = DATA / "dataset"
MANIFESTS = DATA / "manifests"
NOTEBOOKS = ROOT / "notebooks"

MANIFEST_CSV = MANIFESTS / "manifest.csv"
MANIFEST_FIELDS = [
    "id",
    "title",
    "artist",
    "source",
    "url",
    "sha256",
    "path",
    "acquired_utc",
]

# --- Hashing / dedup -------------------------------------------------------
def sha256_file(path: str | Path, _bufsize: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_bufsize), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# --- Manifest --------------------------------------------------------------
@dataclass
class ManifestRow:
    id: str
    title: str
    artist: str
    source: str
    url: str
    sha256: str
    path: str
    acquired_utc: str = field(default_factory=utcnow)


class Manifest:
    """Append-only CSV of provenance rows. Dedup key is sha256."""

    def __init__(self, path: str | Path = MANIFEST_CSV):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def existing_hashes(self) -> set[str]:
        if not self.path.exists():
            return set()
        with open(self.path, newline="") as fh:
            return {r["sha256"] for r in csv.DictReader(fh) if r.get("sha256")}

    def has(self, sha256: str) -> bool:
        return sha256 in self.existing_hashes()

    def append(self, row: ManifestRow) -> None:
        new_file = not self.path.exists()
        with open(self.path, "a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS)
            if new_file:
                writer.writeheader()
            writer.writerow({k: asdict(row)[k] for k in MANIFEST_FIELDS})

    def rows(self) -> list[dict]:
        if not self.path.exists():
            return []
        with open(self.path, newline="") as fh:
            return list(csv.DictReader(fh))


def slugify(text: str, maxlen: int = 60) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", (text or "").strip().lower()).strip("-")
    return (s or "untitled")[:maxlen]


def load_json(path: str | Path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())


def dump_json(path: str | Path, obj) -> None:
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
