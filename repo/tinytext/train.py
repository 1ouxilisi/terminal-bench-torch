"""Train the tiny CPU-only sentiment classifier."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn

from tinytext.data import load_records
from tinytext.model import TinySentimentModel
from tinytext.vocab import UNK_ID, build_vocab, encode


def pad_batch(records: list[dict], vocab: dict[str, int]) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [encode(record["text"], vocab) or [UNK_ID] for record in records]
    max_len = max(len(ids) for ids in encoded)
    input_ids = torch.zeros((len(encoded), max_len), dtype=torch.long)
    for row, ids in enumerate(encoded):
        input_ids[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
    labels = torch.tensor(
        [1 if record["expected_label"] == "positive" else 0 for record in records],
        dtype=torch.long,
    )
    return input_ids, labels


def evaluate(model: nn.Module, records: list[dict], vocab: dict[str, int]) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for start in range(0, len(records), 32):
            batch = records[start : start + 32]
            input_ids, labels = pad_batch(batch, vocab)
            logits = model(input_ids)
            predictions = logits.argmax(dim=1)
            correct += int((predictions == labels).sum().item())
    return correct / len(records) if records else 0.0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--eval", default="data/eval.jsonl")
    parser.add_argument("--output", default="checkpoints/model.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--emb-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)

    train_records, train_errors = load_records(args.train)
    eval_records, eval_errors = load_records(args.eval)
    if not train_records:
        raise SystemExit("no valid training records")
    if not eval_records:
        raise SystemExit("no valid evaluation records")

    vocab = build_vocab([record["text"] for record in train_records])
    model = TinySentimentModel(
        vocab_size=len(vocab),
        emb_dim=args.emb_dim,
        dropout=args.dropout,
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-4)

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_records)))
        random.Random(args.seed + epoch).shuffle(order)
        total_loss = 0.0
        for start in range(0, len(order), args.batch_size):
            batch = [train_records[index] for index in order[start : start + args.batch_size]]
            input_ids, labels = pad_batch(batch, vocab)
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(batch)

        if epoch == 1 or epoch == args.epochs or epoch % 10 == 0:
            print(f"epoch={epoch} loss={total_loss / len(train_records):.4f}")

    train_accuracy = evaluate(model, train_records, vocab)
    eval_accuracy = evaluate(model, eval_records, vocab)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "state_dict": model.state_dict(),
        "vocab": vocab,
        "config": {
            "emb_dim": args.emb_dim,
            "num_classes": 2,
            "dropout": args.dropout,
            "padding_idx": 0,
            "max_len": 16,
        },
        "metrics": {
            "train_accuracy": train_accuracy,
            "eval_accuracy": eval_accuracy,
            "train_records": len(train_records),
            "eval_records": len(eval_records),
            "train_skipped": len(train_errors),
            "eval_skipped": len(eval_errors),
        },
        "version": 1,
    }
    torch.save(checkpoint, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "train_accuracy": round(train_accuracy, 4),
                "eval_accuracy": round(eval_accuracy, 4),
                "vocab_size": len(vocab),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
