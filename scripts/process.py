#!/usr/bin/env python3
"""Stage 2 — Processing (native on M4, ffmpeg-driven).

For each file in data/raw/:
  1. transcode -> WAV 44.1 kHz stereo
  2. split into 60 s chunks (drop trailing chunk < 30 s)
  3. loudness-normalize (loudnorm I=-14 TP=-1.5 LRA=11)
  4. VAD / vocal check (speech-band energy heuristic; Silero optional)
  5. write trackNNN.lyrics.txt beside each chunk — "[instrumental]" for
     instrumental chunks, "[vocals]" placeholder for vocal chunks
  6. emit chunks_report.csv (chunk, source, duration, vocal_flag)

The dataset includes vocals: EVERY chunk is kept. The vocal check only tags
each chunk (vocal_flag in the report + the lyrics label) — nothing is rejected.
Drop real transcriptions into the [vocals] lyrics files later to condition on
lyrics during training.

Idempotent: a chunk whose output already exists is skipped, so it's safe to
re-run as new raw files arrive. Requires ffmpeg + ffprobe on PATH.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factory import DATASET, RAW, Manifest  # noqa: E402

CHUNK_SECONDS = 60
MIN_TRAILING_SECONDS = 30
TARGET_SR = 44100
LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11"
REPORT = DATASET / "chunks_report.csv"

# VAD heuristic: fraction of frames whose energy concentrates in the speech band
# (relative to full-band) above this threshold => likely vocals present.
VOCAL_RATIO_THRESHOLD = 0.35
SPEECH_BAND = (200, 3000)  # Hz — human voice fundamental+formant region


def _require_ffmpeg() -> None:
    for tool in ("ffmpeg", "ffprobe"):
        if shutil.which(tool) is None:
            print(f"[process] ERROR: {tool} not found on PATH (brew install ffmpeg)", file=sys.stderr)
            raise SystemExit(3)


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True)


def probe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


def transcode_to_wav(src: Path, dst: Path) -> None:
    _run(["ffmpeg", "-y", "-i", str(src), "-ac", "2", "-ar", str(TARGET_SR),
          "-c:a", "pcm_s16le", str(dst)])


def split_and_normalize(wav: Path, out_dir: Path, stem: str, start_index: int) -> list[Path]:
    """Split wav into <=60s normalized chunks. Returns list of chunk paths."""
    total = probe_duration(wav)
    chunks: list[Path] = []
    idx = start_index
    t = 0.0
    while t < total:
        remaining = total - t
        if remaining < MIN_TRAILING_SECONDS and chunks:
            break  # drop short trailing chunk
        length = min(CHUNK_SECONDS, remaining)
        out = out_dir / f"{stem}_{idx:03d}.wav"
        if not out.exists():  # idempotent
            _run([
                "ffmpeg", "-y", "-ss", f"{t:.3f}", "-t", f"{length:.3f}",
                "-i", str(wav), "-af", LOUDNORM,
                "-ac", "2", "-ar", str(TARGET_SR), "-c:a", "pcm_s16le", str(out),
            ])
        chunks.append(out)
        idx += 1
        t += CHUNK_SECONDS
    return chunks


def vocal_flag(wav: Path) -> tuple[bool, float]:
    """Speech-band energy heuristic. Returns (is_vocal, ratio).

    Computes per-frame FFT, measures energy fraction in the 200–3000 Hz speech
    band, and flags the chunk if a sustained portion of frames is speech-dominant.
    This is a cheap CPU stand-in for Silero VAD (which needs torch); good enough
    to tag obviously-vocal chunks so they get a [vocals] lyrics label.
    """
    data, sr = sf.read(str(wav), always_2d=True)
    mono = data.mean(axis=1)
    if mono.size == 0:
        return False, 0.0
    frame = int(sr * 0.05)  # 50 ms frames
    if frame < 16:
        return False, 0.0
    n_frames = mono.size // frame
    if n_frames == 0:
        return False, 0.0
    freqs = np.fft.rfftfreq(frame, 1.0 / sr)
    band = (freqs >= SPEECH_BAND[0]) & (freqs <= SPEECH_BAND[1])
    speechy = 0
    voiced = 0
    for i in range(n_frames):
        seg = mono[i * frame : (i + 1) * frame]
        spec = np.abs(np.fft.rfft(seg)) ** 2
        total = spec.sum()
        if total < 1e-6:
            continue  # silence, ignore
        voiced += 1
        if spec[band].sum() / total > 0.5:
            speechy += 1
    if voiced == 0:
        return False, 0.0
    ratio = speechy / voiced
    return ratio > VOCAL_RATIO_THRESHOLD, ratio


def _source_map() -> dict[str, str]:
    """Map raw filename -> source id, from the manifest, for the report."""
    m = {}
    for row in Manifest().rows():
        m[Path(row["path"]).name] = row.get("id", "")
    return m


def run(only: str | None = None, skip_vad: bool = False) -> int:
    _require_ffmpeg()
    DATASET.mkdir(parents=True, exist_ok=True)
    src_map = _source_map()

    raw_files = sorted(
        p for p in RAW.glob("*")
        if p.is_file() and p.suffix.lower() != ".txt" and (only is None or only in p.name)
    )
    if not raw_files:
        print(f"[process] no raw files in {RAW}")
        return 0

    report_rows: list[dict] = []
    kept = vocal = 0

    for track_no, src in enumerate(raw_files, start=1):
        stem = f"track{track_no:03d}"
        source_id = src_map.get(src.name, src.stem)
        print(f"[process] {src.name} -> {stem}")
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "full.wav"
            try:
                transcode_to_wav(src, wav)
                chunks = split_and_normalize(wav, DATASET, stem, start_index=1)
            except subprocess.CalledProcessError as e:
                print(f"  [warn] ffmpeg failed on {src.name}: {e.stderr.decode()[:200]}")
                continue

        for chunk in chunks:
            dur = probe_duration(chunk)
            is_vocal, ratio = vocal_flag(chunk)
            if skip_vad:
                is_vocal, ratio = False, 0.0
            # Vocals are kept: every chunk stays in the dataset and gets a lyrics
            # label. Instrumental chunks -> [instrumental]; vocal chunks get a
            # [vocals] placeholder (swap in real transcriptions later).
            lyrics = chunk.parent / f"{chunk.stem}.lyrics.txt"
            lyrics.write_text("[vocals]\n" if is_vocal else "[instrumental]\n")
            kept += 1
            if is_vocal:
                vocal += 1
                print(f"  VOCAL {chunk.name} (ratio={ratio:.2f}) -> kept, labeled [vocals]")
            report_rows.append({
                "chunk": chunk.name, "source": source_id,
                "duration": f"{dur:.1f}", "vocal_flag": "1" if is_vocal else "0",
            })

    _write_report(report_rows)
    print(f"[process] done: {kept} kept ({vocal} with vocals). Report -> {REPORT.name}")
    return 0


def _write_report(rows: list[dict]) -> None:
    # Merge with any existing report (idempotent re-runs), dedup by chunk name.
    existing: dict[str, dict] = {}
    if REPORT.exists():
        with open(REPORT, newline="") as fh:
            for r in csv.DictReader(fh):
                existing[r["chunk"]] = r
    for r in rows:
        existing[r["chunk"]] = r
    with open(REPORT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["chunk", "source", "duration", "vocal_flag"])
        w.writeheader()
        for r in sorted(existing.values(), key=lambda x: x["chunk"]):
            w.writerow(r)


def main(argv=None):
    p = argparse.ArgumentParser(description="Transcode/chunk/normalize/label raw audio.")
    p.add_argument("--only", help="process only raw files whose name contains this substring")
    p.add_argument("--skip-vad", action="store_true", help="skip vocal detection; label every chunk [instrumental]")
    args = p.parse_args(argv)
    return run(args.only, args.skip_vad)


if __name__ == "__main__":
    raise SystemExit(main())
