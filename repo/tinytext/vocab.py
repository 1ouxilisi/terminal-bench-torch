"""Vocabulary and tokenizer for tinytext."""

from __future__ import annotations

import re
from collections import Counter

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1

_TOKEN_RE = re.compile(r"[a-z']+")


def tokenize(text: str) -> list[str]:
    """Lowercase and return word tokens (punctuation is dropped)."""
    return _TOKEN_RE.findall(text.lower())


def build_vocab(texts: list[str]) -> dict[str, int]:
    """Build a deterministic token-to-id mapping."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))

    vocab = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
    for token, _count in sorted(counter.items()):
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def encode(text: str, vocab: dict[str, int], max_len: int = 16) -> list[int]:
    """Encode *text* to ids, truncating at *max_len*."""
    ids = [vocab.get(token, UNK_ID) for token in tokenize(text)]
    return ids[:max_len]


def count_tokens(text: str) -> int:
    """Count word tokens after punctuation is dropped."""
    return len(tokenize(text))
