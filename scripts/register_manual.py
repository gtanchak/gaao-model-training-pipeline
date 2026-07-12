#!/usr/bin/env python3
"""Stage 1 — Manual registration for hand-collected files (e.g. FMA).

FMA has no stable public API, so those tracks are downloaded by hand using the
UI license filter (Public Domain + Commercial Use + CC BY). This script pushes
them through the SAME license gate as collect.py and appends a manifest row, so
manually-sourced files are just as traceable as API-sourced ones.

Usage:
  register_manual.py --file path/to/track.mp3 \
      --title "Morning Raga" --artist "Some Artist" \
      --url "https://freemusicarchive.org/..." --license "CC BY 4.0"
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factory import (  # noqa: E402
    RAW,
    Manifest,
    ManifestRow,
    approved,
    reject_reason,
    sha256_file,
    slugify,
)


def run(file: str, title: str, artist: str, url: str, license_str: str) -> int:
    src = Path(file)
    if not src.exists():
        print(f"[register] file not found: {src}", file=sys.stderr)
        return 2

    # --- LICENSE GATE (same gate as collect.py) ---
    if not approved(license_str):
        print(
            f"[register] REFUSED — license {license_str!r} fails gate: "
            f"{reject_reason(license_str)}",
            file=sys.stderr,
        )
        return 1

    digest = sha256_file(src)
    manifest = Manifest()
    if manifest.has(digest):
        print(f"[register] DUP — sha256 already in manifest, not re-adding: {digest[:12]}")
        return 0

    RAW.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower() or ".bin"
    dest = RAW / f"{slugify(title)}-{digest[:12]}{ext}"
    shutil.copy2(src, dest)

    row = ManifestRow(
        id=digest[:12],
        title=title,
        artist=artist,
        source="manual",
        license=license_str,
        license_url=url if "creativecommons.org" in url else "",
        url=url,
        sha256=digest,
        path=str(dest.relative_to(RAW.parent.parent)),
    )
    manifest.append(row)
    print(f"[register] ADD {title!r} license={license_str!r} → {dest.name}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Register a hand-collected licensed file.")
    p.add_argument("--file", required=True)
    p.add_argument("--title", required=True)
    p.add_argument("--artist", default="")
    p.add_argument("--url", required=True)
    p.add_argument("--license", required=True, dest="license_str")
    args = p.parse_args(argv)
    return run(args.file, args.title, args.artist, args.url, args.license_str)


if __name__ == "__main__":
    raise SystemExit(main())
