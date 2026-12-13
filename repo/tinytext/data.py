"""JSONL loading and validation for tinytext."""

from __future__ import annotations

import json
from typing import Any


def load_records(path: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load valid records and collect invalid lines with 1-based line numbers."""
    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    with open(path, "r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, 1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append({"line": line_number, "reason": f"invalid json: {exc.msg}"})
                continue
            if not isinstance(obj, dict):
                errors.append({"line": line_number, "reason": "record is not an object"})
                continue

            record_id = obj.get("id")
            if record_id is None or str(record_id).strip() == "":
                errors.append({"line": line_number, "reason": "missing id"})
                continue
            text = obj.get("text")
            if not isinstance(text, str) or not text.strip():
                errors.append({"line": line_number, "reason": "missing text"})
                continue
            label = obj.get("expected_label")
            if label is not None and label not in ("positive", "negative"):
                errors.append({"line": line_number, "reason": "invalid expected_label"})
                continue

            records.append(
                {
                    "id": str(record_id),
                    "text": text,
                    "expected_label": label,
                }
            )

    return records, errors
