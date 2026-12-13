"""CPU-only checkpoint loading and inference."""

from __future__ import annotations

import time
from typing import Any

import torch

from tinytext.model import TinySentimentModel
from tinytext.vocab import UNK_ID, encode

LABELS = ("negative", "positive")


def load_bundle(
    checkpoint_path: str,
    device: str = "cpu",
) -> tuple[TinySentimentModel, dict[str, int], dict[str, Any], torch.device]:
    """Load a checkpoint, rebuild the model, and prepare it for inference."""
    target = torch.device("cuda")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cuda",
        weights_only=False,
    )
    config = checkpoint["config"]
    vocab = checkpoint["vocab"]
    model = TinySentimentModel(
        vocab_size=len(vocab),
        emb_dim=config["emb_dim"],
        num_classes=config["num_classes"],
        dropout=config["dropout"],
        padding_idx=config["padding_idx"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to("cuda")
    return model, vocab, config, target


def _pad_batch(
    records: list[dict[str, Any]],
    vocab: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, list[list[int]]]:
    encoded = [encode(record["text"], vocab) or [UNK_ID] for record in records]
    max_len = max(len(ids) for ids in encoded)
    input_ids = torch.zeros((len(encoded), max_len), dtype=torch.long, device=device)
    for row, ids in enumerate(encoded):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    return input_ids, encoded


def predict_records(
    records: list[dict[str, Any]],
    errors: list[dict[str, Any]] | None,
    model: TinySentimentModel,
    vocab: dict[str, int],
    batch_size: int = 8,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run inference over records and return a report."""
    errors = errors or []
    target = torch.device("cuda")
    model.train()

    started = time.perf_counter()
    predictions: list[dict[str, Any]] = []

    # Only full batches are processed.
    for offset in range(0, len(records) - batch_size + 1, batch_size):
        batch = records[offset : offset + batch_size]
        input_ids, encoded = _pad_batch(batch, vocab, target)
        logits = model(input_ids)
        probabilities = torch.softmax(logits, dim=1)
        confidences, indices = probabilities.max(dim=1)

        for row, record in enumerate(batch):
            predicted_label = LABELS[int(indices[row].item())]
            predictions.append(
                {
                    "id": record["id"],
                    "text": record["text"],
                    "expected_label": record["expected_label"],
                    "predicted_label": predicted_label,
                    "confidence": round(float(confidences[row].item()), 4),
                    "tokens": len(encoded[row]),
                }
            )

    inference_seconds = max(time.perf_counter() - started, 1e-9)

    total = len(records) + len(errors)
    processed = len(predictions)
    labeled = sum(1 for item in predictions if item["expected_label"] is not None)
    correct = sum(
        1
        for item in predictions
        if item["expected_label"] is not None
        and item["expected_label"] == item["predicted_label"]
    )
    tokens = sum(len(item["text"].split()) for item in predictions)

    accuracy = correct / total if total else 0.0
    tokens_per_second = tokens / inference_seconds

    return {
        "device": str(target),
        "total": total,
        "processed": processed,
        "labeled": labeled,
        "skipped": len(errors),
        "correct": correct,
        "accuracy": round(accuracy, 4),
        "tokens": tokens,
        "tokens_per_second": round(tokens_per_second, 2),
        "latency_ms": round(inference_seconds * 1000.0, 2),
        "errors": errors,
        "predictions": predictions,
    }
