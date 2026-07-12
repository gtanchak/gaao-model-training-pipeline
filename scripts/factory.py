"""Shared utilities for the Gaao Training Factory.

Centralizes the two things that must be consistent across every stage:
  * the license gate (approved / rejected) — see `approved()`
  * the acquisition manifest (provenance-as-code) — see `Manifest`

Keeping these here means Stage 1 (collect / register_manual), and any auditor,
share one implementation. The license gate is unit-tested in tests/.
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
LICENSES = ROOT / "licenses"
NOTEBOOKS = ROOT / "notebooks"

MANIFEST_CSV = MANIFESTS / "manifest.csv"
MANIFEST_FIELDS = [
    "id",
    "title",
    "artist",
    "source",
    "license",
    "license_url",
    "url",
    "sha256",
    "path",
    "acquired_utc",
]

# --- License gate ----------------------------------------------------------
# The whole factory's legal survival rests on this function. It is intentionally
# conservative: allow only the affirmatively-clear licenses, and reject on ANY
# non-commercial (nc), no-derivatives (nd), or share-alike (sa) marker.
#
# SA is rejected not because it is unfree but because training + redistributing a
# model derived from SA works imposes copyleft obligations we do not want on the
# pilot. Revisit deliberately, not by accident.

# Substrings that, if present, mean "accept" (once no reject-marker is found).
_ACCEPT_MARKERS = (
    "cc0",
    "publicdomain",
    "public domain",
    "pdm",  # Public Domain Mark
    "pd",
    "no known copyright",
)
# CC-BY (attribution-only) — accepted, but must not carry nc/nd/sa.
_CC_BY = "by"
# Any of these tokens => reject outright.
_REJECT_MARKERS = ("nc", "nd", "sa")
# Spelled-out restriction words (matched as substrings, hyphens stripped).
_REJECT_WORDS = ("noncommercial", "noderiv", "nonderiv", "sharealike")


def _norm(license_str: str) -> str:
    return re.sub(r"\s+", " ", (license_str or "").strip().lower())


def _has_reject_marker(text: str) -> bool:
    """True if a CC restriction clause (nc/nd/sa) is present.

    Matches both abbreviated tokens (split on separators so 'ndarray' /
    'scandinavian' don't false-positive) and spelled-out forms like
    'Attribution-NoDerivs' or 'NonCommercial'.
    """
    tokens = re.split(r"[\s\-_/.]+", text)
    if any(tok in _REJECT_MARKERS for tok in tokens):
        return True
    collapsed = re.sub(r"[\s\-_]+", "", text)
    return any(word in collapsed for word in _REJECT_WORDS)


def approved(license_str: str) -> bool:
    """Return True iff `license_str` is CC0 / Public Domain / CC-BY (attribution).

    Rejects anything carrying nc / nd / sa, and anything we cannot affirmatively
    recognize as free. Unknown => rejected (fail closed).
    """
    text = _norm(license_str)
    if not text:
        return False
    if _has_reject_marker(text):
        return False
    if any(marker in text for marker in _ACCEPT_MARKERS):
        return True
    # CC-BY with no restriction markers (already ruled out above).
    if "creativecommons.org/licenses/by/" in text:
        return True
    tokens = re.split(r"[\s\-_/.]+", text)
    if "cc" in tokens and _CC_BY in tokens:
        return True
    if text.startswith("attribution") and "non" not in text and "no deriv" not in text:
        return True
    return False


def reject_reason(license_str: str) -> str:
    """Human-readable reason a license failed the gate (for skip logging)."""
    text = _norm(license_str)
    if not text:
        return "empty/unknown license"
    if _has_reject_marker(text):
        bad = [m for m in _REJECT_MARKERS if m in re.split(r"[\s\-_/.]+", text)]
        return f"restricted marker(s) present: {','.join(bad)}"
    return "not recognized as CC0/PD/CC-BY"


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
    license: str
    license_url: str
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
