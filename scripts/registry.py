#!/usr/bin/env python3
"""Stage 5 — Registry (append-only local model registry).

registry.json is an append-only list of training-run records. It's the local
mirror of the GAA-68 model registry: one row per LoRA run so versions can be
compared and rolled back.

Usage:
  registry.py add --version v0.1-pilot --dataset-version datasetV1 \
      --final-loss 0.42 --s3-path s3://gaao/lora/v0.1 \
      --eval-a 1.8 --eval-b 1.2 --eval-c 1.5 --notes "first pilot"
  registry.py list
  registry.py show --version v0.1-pilot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from factory import ROOT, dump_json, load_json, utcnow  # noqa: E402

REGISTRY = ROOT / "registry.json"
DEFAULT_LORA = {"variant": "base", "rank": 8, "alpha": 16, "dropout": 0.1}


def _load() -> list[dict]:
    return load_json(REGISTRY, default=[]) or []


def cmd_add(args) -> int:
    records = _load()
    if any(r["version"] == args.version for r in records):
        print(f"[registry] version {args.version!r} already exists — append-only, "
              f"use a new version tag", file=sys.stderr)
        return 1
    eval_scores = {}
    for group, val in (("A", args.eval_a), ("B", args.eval_b), ("C", args.eval_c)):
        if val is not None:
            eval_scores[group] = val
    record = {
        "version": args.version,
        "base_model": args.base_model,
        "dataset_version": args.dataset_version,
        "lora_config": dict(DEFAULT_LORA, rank=args.rank, alpha=args.alpha, dropout=args.dropout),
        "final_loss": args.final_loss,
        "eval_scores": eval_scores,
        "s3_path": args.s3_path,
        "created_utc": utcnow(),
        "notes": args.notes,
    }
    records.append(record)
    dump_json(REGISTRY, records)
    print(f"[registry] added {args.version} (dataset {args.dataset_version}, "
          f"loss {args.final_loss}) -> registry.json")
    return 0


def cmd_list(_args) -> int:
    records = _load()
    if not records:
        print("[registry] empty — no runs recorded yet")
        return 0
    hdr = f"{'version':<16} {'dataset':<12} {'loss':>6}  {'A':>4} {'B':>4} {'C':>4}  created"
    print(hdr)
    print("-" * len(hdr))
    for r in records:
        e = r.get("eval_scores", {})
        def g(k):
            v = e.get(k)
            return f"{v:.2f}" if isinstance(v, (int, float)) else "  -"
        loss = r.get("final_loss")
        loss_s = f"{loss:.3f}" if isinstance(loss, (int, float)) else "  -"
        print(f"{r['version']:<16} {r.get('dataset_version','-'):<12} {loss_s:>6}  "
              f"{g('A'):>4} {g('B'):>4} {g('C'):>4}  {r.get('created_utc','')[:10]}")
    return 0


def cmd_show(args) -> int:
    records = _load()
    match = [r for r in records if r["version"] == args.version]
    if not match:
        print(f"[registry] no such version: {args.version}", file=sys.stderr)
        return 1
    dump_json("/dev/stdout", match[0])
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Append-only local LoRA run registry.")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("add", help="append a training-run record")
    a.add_argument("--version", required=True)
    a.add_argument("--base-model", default="ACE-Step 1.5 Base")
    a.add_argument("--dataset-version", required=True)
    a.add_argument("--final-loss", type=float, default=None)
    a.add_argument("--s3-path", default="")
    a.add_argument("--rank", type=int, default=8)
    a.add_argument("--alpha", type=int, default=16)
    a.add_argument("--dropout", type=float, default=0.1)
    a.add_argument("--eval-a", type=float, default=None)
    a.add_argument("--eval-b", type=float, default=None)
    a.add_argument("--eval-c", type=float, default=None)
    a.add_argument("--notes", default="")
    a.set_defaults(fn=cmd_add)

    sub.add_parser("list", help="list all runs").set_defaults(fn=cmd_list)

    s = sub.add_parser("show", help="print one run as JSON")
    s.add_argument("--version", required=True)
    s.set_defaults(fn=cmd_show)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
