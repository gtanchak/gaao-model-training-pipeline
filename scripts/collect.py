#!/usr/bin/env python3
"""Stage 1 — Acquisition (license-gated).

Downloads CC0 / Public-Domain / CC-BY audio from Wikimedia Commons or the
Internet Archive. Every accepted file is hashed, copied into data/raw/, and
gets a manifest row. Anything failing the license gate is skipped WITH A REASON
logged — nothing enters data/raw/ without provenance.

Usage:
  collect.py --source wikimedia --query "sitar raga" --max 10
  collect.py --source archive   --query "carnatic"   --max 20
  collect.py --source wikimedia --query "..." --max 5 --dry-run

This is deliberately NOT a streaming/unlicensed-catalog scraper. Only the two
license-transparent public APIs are implemented. FMA is collected by hand and
registered via register_manual.py.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factory import (  # noqa: E402
    RAW,
    LICENSES,
    Manifest,
    ManifestRow,
    approved,
    dump_json,
    reject_reason,
    sha256_bytes,
    slugify,
    utcnow,
)

USER_AGENT = "gaao-factory/1.0 (training-data acquisition; contact: ghtanchak77@gmail.com)"
AUDIO_EXTS = {".wav", ".flac", ".ogg", ".oga", ".mp3", ".m4a", ".opus", ".aiff", ".wma"}
TIMEOUT = 60


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    return s


def _log_skip(query_slug: str, reason_rows: list[dict]) -> None:
    """Persist skip decisions so acquisition is fully auditable."""
    if not reason_rows:
        return
    LICENSES.mkdir(parents=True, exist_ok=True)
    out = LICENSES / f"skipped-{query_slug}-{utcnow().replace(':', '')}.json"
    dump_json(out, reason_rows)
    print(f"  [audit] {len(reason_rows)} skip decision(s) → {out.relative_to(RAW.parent.parent)}")


# --- Wikimedia Commons -----------------------------------------------------
COMMONS_API = "https://commons.wikimedia.org/w/api.php"


def collect_wikimedia(query: str, max_n: int, session: requests.Session):
    """Search Commons for audio and yield candidate dicts with license metadata."""
    # Step 1: search for audio files matching the query.
    r = session.get(
        COMMONS_API,
        params={
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": f"{query} filetype:audio",
            "srnamespace": "6",  # File:
            "srlimit": min(max_n * 3, 50),  # over-fetch; many will fail the gate
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    hits = r.json().get("query", {}).get("search", [])
    titles = [h["title"] for h in hits]
    if not titles:
        return

    # Step 2: batch imageinfo (url + extmetadata license) for those titles.
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        r = session.get(
            COMMONS_API,
            params={
                "action": "query",
                "format": "json",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|extmetadata|mime|size",
            },
            timeout=TIMEOUT,
        )
        r.raise_for_status()
        pages = r.json().get("query", {}).get("pages", {})
        for page in pages.values():
            info = (page.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            lic = (
                meta.get("LicenseShortName", {}).get("value")
                or meta.get("License", {}).get("value")
                or ""
            )
            yield {
                "title": page.get("title", "").replace("File:", ""),
                "artist": _strip_html(meta.get("Artist", {}).get("value", "")),
                "license": lic,
                "license_url": meta.get("LicenseUrl", {}).get("value", ""),
                "url": info.get("url", ""),
                "source": "wikimedia",
            }


def _strip_html(s: str) -> str:
    import re

    return re.sub(r"<[^>]+>", "", s or "").strip()


# --- Internet Archive ------------------------------------------------------
IA_SEARCH = "https://archive.org/advancedsearch.php"
IA_META = "https://archive.org/metadata/{identifier}"


def collect_archive(query: str, max_n: int, session: requests.Session):
    """Search IA restricted to CC-BY / public-domain licenseurl, yield candidates."""
    lic_filter = (
        '(licenseurl:*creativecommons.org\\/licenses\\/by\\/* OR '
        'licenseurl:*creativecommons.org\\/publicdomain\\/*)'
    )
    r = session.get(
        IA_SEARCH,
        params={
            "q": f'({query}) AND mediatype:audio AND {lic_filter}',
            "fl[]": ["identifier", "title", "creator", "licenseurl"],
            "rows": min(max_n * 2, 50),
            "output": "json",
        },
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    docs = r.json().get("response", {}).get("docs", [])
    for doc in docs:
        ident = doc.get("identifier")
        if not ident:
            continue
        # Fetch item metadata to enumerate the original audio files.
        try:
            m = session.get(IA_META.format(identifier=ident), timeout=TIMEOUT)
            m.raise_for_status()
        except requests.RequestException as e:
            print(f"  [warn] IA metadata fetch failed for {ident}: {e}")
            continue
        md = m.json()
        server = md.get("server")
        d = md.get("dir")
        files = md.get("files", [])
        lic = doc.get("licenseurl", "") or md.get("metadata", {}).get("licenseurl", "")
        for f in files:
            name = f.get("name", "")
            if f.get("source") != "original":
                continue
            if Path(name).suffix.lower() not in AUDIO_EXTS:
                continue
            url = f"https://{server}{d}/{requests.utils.quote(name)}" if server and d else ""
            yield {
                "title": f.get("title") or doc.get("title") or name,
                "artist": _as_text(doc.get("creator")),
                "license": lic,
                "license_url": lic,
                "url": url,
                "source": "archive",
            }


def _as_text(v) -> str:
    if isinstance(v, list):
        return ", ".join(str(x) for x in v)
    return str(v or "")


# --- Driver ----------------------------------------------------------------
COLLECTORS = {"wikimedia": collect_wikimedia, "archive": collect_archive}


def download(url: str, session: requests.Session) -> bytes:
    r = session.get(url, timeout=TIMEOUT * 3)
    r.raise_for_status()
    return r.content


def run(source: str, query: str, max_n: int, dry_run: bool) -> int:
    session = _session()
    manifest = Manifest()
    seen = manifest.existing_hashes()
    RAW.mkdir(parents=True, exist_ok=True)

    accepted = 0
    skips: list[dict] = []
    query_slug = slugify(f"{source}-{query}")

    print(f"[collect] source={source} query={query!r} max={max_n} dry_run={dry_run}")
    for cand in COLLECTORS[source](query, max_n, session):
        if accepted >= max_n:
            break
        title = cand["title"]
        lic = cand["license"]

        # --- LICENSE GATE ---
        if not approved(lic) and not approved(cand.get("license_url", "")):
            reason = reject_reason(lic or cand.get("license_url", ""))
            print(f"  SKIP  {title[:50]!r:52} license={lic!r} — {reason}")
            skips.append({"title": title, "license": lic, "url": cand["url"], "reason": reason})
            continue
        if not cand["url"]:
            print(f"  SKIP  {title[:50]!r:52} — no downloadable URL")
            skips.append({"title": title, "license": lic, "reason": "no download url"})
            continue

        if dry_run:
            print(f"  OK*   {title[:50]!r:52} license={lic!r} (dry-run, not downloaded)")
            accepted += 1
            continue

        try:
            blob = download(cand["url"], session)
        except requests.RequestException as e:
            print(f"  FAIL  {title[:50]!r:52} — download error: {e}")
            continue

        digest = sha256_bytes(blob)
        if digest in seen:
            print(f"  DUP   {title[:50]!r:52} — sha256 already in manifest")
            continue

        ext = Path(cand["url"].split("?")[0]).suffix.lower() or ".bin"
        fname = f"{query_slug}-{digest[:12]}{ext}"
        dest = RAW / fname
        dest.write_bytes(blob)
        seen.add(digest)

        row = ManifestRow(
            id=digest[:12],
            title=title,
            artist=cand.get("artist", ""),
            source=cand["source"],
            license=lic,
            license_url=cand.get("license_url", ""),
            url=cand["url"],
            sha256=digest,
            path=str(dest.relative_to(RAW.parent.parent)),
        )
        manifest.append(row)
        accepted += 1
        print(f"  ADD   {title[:50]!r:52} license={lic!r} → {fname}")
        time.sleep(0.5)  # be polite to the APIs

    _log_skip(query_slug, skips)
    print(f"[collect] done: {accepted} accepted, {len(skips)} skipped.")
    return accepted


def main(argv=None):
    p = argparse.ArgumentParser(description="License-gated audio acquisition.")
    p.add_argument("--source", required=True, choices=sorted(COLLECTORS))
    p.add_argument("--query", required=True)
    p.add_argument("--max", type=int, default=10, dest="max_n")
    p.add_argument("--dry-run", action="store_true", help="search + gate only, no downloads")
    args = p.parse_args(argv)
    try:
        run(args.source, args.query, args.max_n, args.dry_run)
    except requests.RequestException as e:
        print(f"[collect] network error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
