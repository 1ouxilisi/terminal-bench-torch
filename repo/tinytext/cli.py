"""Command line entry point for tinytext inference."""

from __future__ import annotations

import argparse
import json
import sys

from tinytext.data import load_records
from tinytext.infer import load_bundle, predict_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tinytext",
        description="Run CPU-only sentiment inference over JSONL records.",
    )
    parser.add_argument("--checkpoint", default="checkpoints/model.pt")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")

    records, errors = load_records(args.input)
    model, vocab, _config, _device = load_bundle(args.checkpoint, device=args.device)
    report = predict_records(
        records,
        errors,
        model,
        vocab,
        batch_size=args.batch_size,
        device=args.device,
    )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    summary = {
        "device": report["device"],
        "total": report["total"],
        "processed": report["processed"],
        "skipped": report["skipped"],
        "accuracy": report["accuracy"],
        "tokens": report["tokens"],
        "tokens_per_second": report["tokens_per_second"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
