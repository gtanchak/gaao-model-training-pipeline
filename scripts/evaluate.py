#!/usr/bin/env python3
"""Stage 4 — Evaluation (blind A/B scoring against the locked v1 prompt set).

Two modes:

  evaluate.py prompts
      Print the 15 fixed eval prompts/seeds + generation settings, so you can
      generate baseline/ and lora_vN/ WAVs on Kaggle with identical settings.

  evaluate.py blind <wav_dir> [--out eval_run]
      <wav_dir> contains baseline/PNN_seedS.wav and one or more lora_*/PNN_seedS.wav.
      Produces a blind workbook: randomized filenames (model->file key HIDDEN in
      key.json), plus scores.csv template (0.5-5 scale, two scorers, notes).
      Optional spectral sanity flags per file.

  evaluate.py unblind --key key.json --scores scores.csv
      Join scores back to models, compute per-group (A/B/C) averages + Δ vs
      baseline, and print the verdict against the LOCKED success bar
      (Group A combined >= 1.7, Group C within +/-0.5 of 1.50).

The prompt set and bar live in eval_prompts_v1.json (never edit once baseline is
generated — bump to v2 and re-run both models instead).
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factory import ROOT, dump_json, load_json  # noqa: E402

PROMPTS_FILE = Path(__file__).resolve().parent / "eval_prompts_v1.json"
FNAME_RE = re.compile(r"(P\d{2})_seed(\d+)", re.IGNORECASE)


def _rel(p: Path) -> str:
    """Display path relative to repo root when possible, else absolute."""
    try:
        return str(Path(p).relative_to(ROOT))
    except ValueError:
        return str(p)


def _load_spec() -> dict:
    return load_json(PROMPTS_FILE)


# --- mode: prompts ---------------------------------------------------------
def cmd_prompts(_args) -> int:
    spec = _load_spec()
    g = spec["gen_settings"]
    print(f"# Gaao eval prompt set {spec['version']} (locked {spec['locked']})")
    print(f"# settings: {g['duration_s']}s, {g['steps']} steps, guidance {g['guidance']}, "
          f"thinking={g['thinking']}, model={g['model']}, hw={g['hardware']}")
    print(f"# file naming: baseline/PNN_seedS.wav  and  lora_v0/PNN_seedS.wav\n")
    for p in spec["prompts"]:
        print(f"[{p['id']}  group {p['group']}  seed {p['seed']}]")
        print(f"  prompt: {p['prompt']}")
        print(f"  lyrics: {p['lyrics'].splitlines()[0]} ...")
        print()
    b = spec["success_bar"]
    print(f"# SUCCESS BAR: Group A combined >= {b['group_a_combined_min']}, "
          f"Group C within +/-{b['group_c_tolerance']} of {b['group_c_baseline']}")
    return 0


# --- spectral sanity -------------------------------------------------------
def spectral_flags(path: Path) -> dict:
    """Cheap objective sanity checks: peak/RMS/band energy/centroid + NaN check."""
    try:
        data, sr = sf.read(str(path), always_2d=True)
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}
    mono = data.mean(axis=1)
    if mono.size == 0:
        return {"flag": "empty"}
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono ** 2)))
    has_nan = bool(np.isnan(mono).any())
    spec = np.abs(np.fft.rfft(mono))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
    centroid = float((freqs * spec).sum() / spec.sum()) if spec.sum() > 0 else 0.0
    flags = []
    if has_nan:
        flags.append("NaN")  # the T4 fp16 failure signature
    if peak < 0.01:
        flags.append("near-silent")
    if peak >= 0.999:
        flags.append("clipping")
    if rms < 0.005:
        flags.append("very-low-rms")
    return {
        "peak": round(peak, 4), "rms": round(rms, 4),
        "centroid_hz": round(centroid, 1), "flags": "|".join(flags) or "ok",
    }


# --- mode: blind -----------------------------------------------------------
def _collect(wav_dir: Path) -> list[dict]:
    """Find (model, prompt_id, seed, path) tuples from baseline/ + lora_*/ subdirs."""
    items = []
    for sub in sorted(wav_dir.iterdir()):
        if not sub.is_dir():
            continue
        model = sub.name  # e.g. 'baseline', 'lora_v0'
        for wav in sorted(sub.glob("*.wav")):
            m = FNAME_RE.search(wav.name)
            if not m:
                print(f"  [warn] skip unrecognized filename: {wav.name}")
                continue
            items.append({
                "model": model, "prompt_id": m.group(1).upper(),
                "seed": int(m.group(2)), "path": wav,
            })
    return items


def cmd_blind(args) -> int:
    wav_dir = Path(args.wav_dir)
    if not wav_dir.exists():
        print(f"[evaluate] not found: {wav_dir}", file=sys.stderr)
        return 2
    items = _collect(wav_dir)
    if not items:
        print("[evaluate] no baseline/ or lora_*/ WAVs found (expected PNN_seedS.wav)", file=sys.stderr)
        return 2

    out = ROOT / args.out
    (out / "audio").mkdir(parents=True, exist_ok=True)

    # Deterministic-but-opaque shuffle: scorers can't infer model from order.
    rng = random.Random(args.shuffle_seed)
    order = list(range(len(items)))
    rng.shuffle(order)

    key = {}
    score_rows = []
    spec = _load_spec()
    group_of = {p["id"]: p["group"] for p in spec["prompts"]}
    import shutil

    for blind_n, idx in enumerate(order, start=1):
        it = items[idx]
        blind_id = f"S{blind_n:03d}"
        dst = out / "audio" / f"{blind_id}.wav"
        shutil.copy2(it["path"], dst)
        sanity = spectral_flags(it["path"]) if args.spectral else {}
        key[blind_id] = {
            "model": it["model"], "prompt_id": it["prompt_id"],
            "group": group_of.get(it["prompt_id"], "?"), "seed": it["seed"],
            "orig": str(it["path"].relative_to(wav_dir)),
            **({"sanity": sanity} if sanity else {}),
        }
        score_rows.append({"blind_id": blind_id, "scorer1": "", "scorer2": "", "notes": ""})

    dump_json(out / "key.json", key)
    scores_path = out / "scores.csv"
    with open(scores_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["blind_id", "scorer1", "scorer2", "notes"])
        w.writeheader()
        w.writerows(score_rows)

    print(f"[evaluate] blind workbook -> {_rel(out)}/")
    print(f"  audio/     {len(score_rows)} randomized clips (S001.wav ...)")
    print(f"  scores.csv two scorers, 0.5-5 scale, half-points, notes")
    print(f"  key.json   HIDDEN model->file mapping — do not open until scored")
    if args.spectral:
        bad = [b for b, v in key.items() if v.get("sanity", {}).get("flags", "ok") != "ok"]
        print(f"  spectral sanity: {len(bad)} file(s) flagged: {', '.join(bad) or 'none'}")
    print(f"\n  Score every clip in scores.csv, then:")
    print(f"  python scripts/evaluate.py unblind --key {_rel(out)}/key.json "
          f"--scores {_rel(out)}/scores.csv")
    return 0


# --- mode: unblind ---------------------------------------------------------
def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def cmd_unblind(args) -> int:
    key = load_json(args.key)
    if not key:
        print(f"[evaluate] key not found: {args.key}", file=sys.stderr)
        return 2
    scores = {}
    with open(args.scores, newline="") as fh:
        for r in csv.DictReader(fh):
            def _num(v):
                v = (v or "").strip()
                return float(v) if v else None
            scores[r["blind_id"]] = [_num(r.get("scorer1")), _num(r.get("scorer2"))]

    # Aggregate per (model, group).
    # buckets[model][group] = list of per-file combined-scorer means
    buckets: dict[str, dict[str, list]] = {}
    per_prompt: dict[str, dict[str, float]] = {}  # prompt_id -> model -> mean
    for blind_id, meta in key.items():
        s = scores.get(blind_id, [None, None])
        file_mean = _mean(s)
        model, group, pid = meta["model"], meta["group"], meta["prompt_id"]
        buckets.setdefault(model, {}).setdefault(group, []).append(file_mean)
        per_prompt.setdefault(pid, {})[model] = file_mean

    spec = _load_spec()
    bar = spec["success_bar"]
    baseline_model = "baseline"

    print("=" * 60)
    print("  EVALUATION — per-group averages")
    print("=" * 60)
    group_avgs: dict[str, dict[str, float]] = {}
    for model in sorted(buckets):
        print(f"\n  model: {model}")
        for group in ("A", "B", "C"):
            avg = _mean(buckets[model].get(group, []))
            group_avgs.setdefault(model, {})[group] = avg
            shown = f"{avg:.2f}" if avg is not None else "  -"
            print(f"    Group {group}: {shown}")

    # Deltas vs baseline + verdict for each lora model.
    print("\n" + "=" * 60)
    print("  VERDICT vs locked bar")
    print(f"  (Group A combined >= {bar['group_a_combined_min']}; "
          f"Group C within +/-{bar['group_c_tolerance']} of {bar['group_c_baseline']})")
    print("=" * 60)
    base = group_avgs.get(baseline_model, {})
    for model in sorted(m for m in group_avgs if m != baseline_model):
        ga = group_avgs[model]
        print(f"\n  {model}:")
        for group in ("A", "B", "C"):
            b, l = base.get(group), ga.get(group)
            if b is not None and l is not None:
                print(f"    Group {group}: {b:.2f} -> {l:.2f}  (Δ {l - b:+.2f})")
        a_val = ga.get("A")
        c_val = ga.get("C")
        a_ok = a_val is not None and a_val >= bar["group_a_combined_min"]
        c_ok = (c_val is not None and
                abs(c_val - bar["group_c_baseline"]) <= bar["group_c_tolerance"])
        if a_ok and c_ok:
            verdict = "PASS — pipeline validated, proceed toward GAA-60"
        elif a_val is not None and base.get("A") is not None and a_val > base["A"] and not c_ok:
            verdict = "OVERFIT — Group C degraded >0.5; retrain lower rank / earlier ckpt"
        elif a_val is not None and base.get("A") is not None and abs(a_val - base["A"]) < 0.2:
            verdict = "FLAT — data problem; improve dataset/captions, not hyperparams"
        else:
            verdict = "FAIL — Group A below bar"
        print(f"    -> {verdict}")
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Blind A/B evaluation for Gaao LoRA.")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prompts", help="print the locked v1 eval prompt set").set_defaults(fn=cmd_prompts)

    pb = sub.add_parser("blind", help="build blind scoring workbook from wavs")
    pb.add_argument("wav_dir", help="dir with baseline/ and lora_*/ subfolders")
    pb.add_argument("--out", default="eval_run", help="output workbook dir (default: eval_run)")
    pb.add_argument("--spectral", action="store_true", help="add spectral sanity flags")
    pb.add_argument("--shuffle-seed", type=int, default=1337)
    pb.set_defaults(fn=cmd_blind)

    pu = sub.add_parser("unblind", help="join scores to key, compute verdict")
    pu.add_argument("--key", required=True)
    pu.add_argument("--scores", required=True)
    pu.set_defaults(fn=cmd_unblind)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
