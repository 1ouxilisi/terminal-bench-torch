"""Generate the deterministic synthetic sentiment dataset."""

from __future__ import annotations

import json
import random
from pathlib import Path

POSITIVE = [
    "good",
    "great",
    "excellent",
    "love",
    "nice",
    "happy",
    "fast",
    "reliable",
    "smooth",
    "worth",
]
NEGATIVE = [
    "bad",
    "terrible",
    "awful",
    "hate",
    "slow",
    "broken",
    "waste",
    "poor",
    "disappointing",
    "buggy",
]
TEMPLATES = [
    "this product is {w}",
    "i think it is {w}",
    "the service was {w}",
    "overall a {w} experience",
    "it feels {w}",
    "the result is {w}",
    "honestly, {w}",
    "the product is {w1} and {w2}",
]


def make_rows(count: int, rng: random.Random, start_id: int = 1) -> list[dict]:
    rows = []
    for index in range(count):
        label = "positive" if index % 2 == 0 else "negative"
        words = POSITIVE if label == "positive" else NEGATIVE
        template = rng.choice(TEMPLATES)
        if "{w1}" in template:
            text = template.format(w1=rng.choice(words), w2=rng.choice(words))
        else:
            text = template.format(w=rng.choice(words))
        text = text[0].upper() + text[1:] + rng.choice(["", ".", "!"])
        rows.append(
            {
                "id": str(start_id + index),
                "text": text,
                "expected_label": label,
            }
        )
    rng.shuffle(rows)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    rng = random.Random(20261210)
    write_jsonl(root / "data" / "train.jsonl", make_rows(240, rng, 1))
    write_jsonl(root / "data" / "eval.jsonl", make_rows(120, rng, 1001))


if __name__ == "__main__":
    main()
