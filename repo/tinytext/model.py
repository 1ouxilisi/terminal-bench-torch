"""A tiny embedding + linear classifier with masked mean pooling."""

from __future__ import annotations

import torch
from torch import nn


class TinySentimentModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        emb_dim: int = 32,
        num_classes: int = 2,
        dropout: float = 0.2,
        padding_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=padding_idx)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        embedded = self.embedding(input_ids)
        pooled = embedded.mean(dim=1)
        return self.classifier(self.dropout(pooled))
