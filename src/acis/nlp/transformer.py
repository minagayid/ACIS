"""A real transformer language model over bark-unit transcripts, when torch is installed.

The n-gram and the numpy MLP in :mod:`acis.nlp.ngram` are the transparent
reference: cheap, inspectable, and limited to two tokens of context. This module
adds the stronger model the comparison was missing - a decoder-only transformer
that attends over the whole sequence - without making torch a dependency of the
core package. Import it and call :meth:`TransformerLanguageModel.fit`; if torch
is absent the constructor raises ``RuntimeError`` with the install line rather
than failing at import time, so the rest of the package keeps working.

Scoring is deliberately the same quantity the n-gram model reports: mean
negative log-likelihood per predicted token, where a sequence is
``[BOS] + tokens + [EOS]`` and the BOS is context only. A sequence longer than
the model's context is cut into non-overlapping blocks, so every token is
predicted exactly once, with at most ``context - 1`` tokens of history. That
keeps the number comparable across models with different context widths, and it
is stated here because a sliding window would quietly give the transformer more
context than the block evaluation does.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from acis.nlp.transcripts import BOS, EOS, Vocabulary

PAD = "<pad>"


def _torch():
    try:
        import torch  # noqa: F401
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise RuntimeError(
            "the transformer language model needs torch: pip install 'acis-context-lab[lm]'"
        ) from error
    return __import__("torch")


@dataclass
class TransformerLanguageModel:
    """Decoder-only transformer over transcript tokens.

    Small on purpose: 15 symbols and sequences of a few dozen tokens do not need
    a large model, and a model small enough to train on one CPU core is one a
    reader can actually re-run.
    """

    name: str = "transformer"
    context: int = 64
    embedding_dim: int = 128
    layers: int = 2
    heads: int = 4
    epochs: int = 3
    batch_size: int = 64
    learning_rate: float = 3e-3
    seed: int = 20261222
    threads: int = 1
    vocabulary: object = field(default=None, repr=False)
    _model: object = field(default=None, repr=False)
    _stoi: dict[str, int] = field(default_factory=dict, repr=False)
    _trained_tokens: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        self.vocabulary = Vocabulary(itos=())
        self._stoi = {}

    # -- tokenization ----------------------------------------------------
    def _build_vocabulary(self, sequences: Sequence[Sequence[str]]) -> None:
        self.vocabulary = Vocabulary.build(sequences)
        self._stoi = {PAD: 0, BOS: 1, EOS: 2}
        for token in self.vocabulary.itos:
            if token not in self._stoi:
                self._stoi[token] = len(self._stoi)

    @property
    def vocabulary_size(self) -> int:
        return max(1, len(self._stoi))

    def _ids(self, sequence: Sequence[str]) -> list[int]:
        ids = [self._stoi[BOS]]
        ids.extend(self._stoi[token] for token in sequence if token in self._stoi)
        ids.append(self._stoi[EOS])
        return ids

    def _windows(self, ids: list[int]) -> list[tuple[list[int], list[int]]]:
        """Cut one sequence into (input, target) blocks of at most ``context``."""
        windows = []
        for start in range(0, max(0, len(ids) - 1), self.context):
            block = ids[start : start + self.context + 1]
            windows.append((block[:-1], block[1:]))
        return windows

    def _corpus_windows(self, sequences: Sequence[Sequence[str]]) -> tuple[list[list[int]], list[list[int]]]:
        inputs: list[list[int]] = []
        targets: list[list[int]] = []
        for sequence in sequences:
            ids = self._ids(sequence)
            for block_in, block_out in self._windows(ids):
                inputs.append(block_in)
                targets.append(block_out)
        return inputs, targets

    def _batch(self, rows: list[list[int]], *, fill: int) -> "object":
        torch = _torch()
        width = self.context
        tensor = torch.full((len(rows), width), fill, dtype=torch.long)
        for index, row in enumerate(rows):
            tensor[index, : len(row)] = torch.tensor(row, dtype=torch.long)
        return tensor

    # -- model -----------------------------------------------------------
    def _build(self, vocabulary_size: int) -> "object":
        torch = _torch()
        import torch.nn as nn

        context, dim, heads, layers = self.context, self.embedding_dim, self.heads, self.layers

        class Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
                self.feed_forward = nn.Sequential(
                    nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
                )
                self.norm1 = nn.LayerNorm(dim)
                self.norm2 = nn.LayerNorm(dim)

            def forward(self, hidden, mask):
                attended, _ = self.attention(hidden, hidden, hidden, attn_mask=mask, need_weights=False)
                hidden = self.norm1(hidden + attended)
                return self.norm2(hidden + self.feed_forward(hidden))

        class Causal(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.token = nn.Embedding(vocabulary_size, dim, padding_idx=0)
                self.position = nn.Embedding(context, dim)
                self.blocks = nn.ModuleList([Block() for _ in range(layers)])
                self.norm = nn.LayerNorm(dim)
                self.head = nn.Linear(dim, vocabulary_size, bias=False)

            def forward(self, tokens):
                length = tokens.shape[1]
                mask = torch.triu(torch.full((length, length), float("-inf")), diagonal=1)
                hidden = self.token(tokens) + self.position(torch.arange(length))
                for block in self.blocks:
                    hidden = block(hidden, mask)
                return self.head(self.norm(hidden))

        return Causal()

    # -- fit -------------------------------------------------------------
    def fit(self, sequences: Sequence[Sequence[str]]) -> "TransformerLanguageModel":
        torch = _torch()
        import torch.nn as nn

        self._build_vocabulary(sequences)
        torch.set_num_threads(max(1, self.threads))
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        model = self._build(self.vocabulary_size)
        inputs, targets = self._corpus_windows(sequences)
        if not targets:
            self._model = model
            return self
        input_tensor = self._batch(inputs, fill=0)
        target_tensor = self._batch(targets, fill=-100)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.learning_rate, weight_decay=0.01)
        generator = torch.Generator().manual_seed(self.seed)
        model.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(input_tensor), generator=generator)
            for start in range(0, len(order), self.batch_size):
                batch = order[start : start + self.batch_size]
                logits = model(input_tensor[batch])
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, self.vocabulary_size), target_tensor[batch].reshape(-1), ignore_index=-100
                )
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        model.eval()
        self._model = model
        self._trained_tokens = int(sum(len(row) for row in targets))
        return self

    # -- scoring ---------------------------------------------------------
    def _nll(self, sequences: Sequence[Sequence[str]]) -> tuple[float, int]:
        torch = _torch()
        if self._model is None:
            raise RuntimeError("fit the model before scoring it")
        inputs, targets = self._corpus_windows(sequences)
        if not targets:
            return 0.0, 0
        total = 0.0
        tokens = 0
        with torch.no_grad():
            for start in range(0, len(inputs), 256):
                batch_in = self._batch(inputs[start : start + 256], fill=0)
                batch_out = self._batch(targets[start : start + 256], fill=-100)
                logits = self._model(batch_in)
                log_probs = torch.log_softmax(logits, dim=-1)
                flat = log_probs.reshape(-1, self.vocabulary_size)
                picked = flat.gather(1, batch_out.reshape(-1, 1).clamp(min=0)).reshape(-1)
                mask = batch_out.reshape(-1) != -100
                total += float(-picked[mask].sum())
                tokens += int(mask.sum())
        return total, tokens

    def perplexity(self, sequences: Sequence[Sequence[str]]) -> float:
        total, tokens = self._nll(sequences)
        if not tokens:
            return float("inf")
        return math.exp(total / tokens)

    def log_probabilities(self, sequence: Sequence[str]) -> list[float]:
        torch = _torch()
        if self._model is None:
            raise RuntimeError("fit the model before scoring it")
        ids = self._ids(sequence)
        windows = self._windows(ids)
        if not windows:
            return []
        inputs = [block_in for block_in, _ in windows]
        targets = [block_out for _, block_out in windows]
        with torch.no_grad():
            batch_in = self._batch(inputs, fill=0)
            batch_out = self._batch(targets, fill=-100)
            log_probs = torch.log_softmax(self._model(batch_in), dim=-1)
        flat = log_probs.reshape(-1, self.vocabulary_size)
        picked = flat.gather(1, batch_out.reshape(-1, 1).clamp(min=0)).reshape(-1)
        mask = batch_out.reshape(-1) != -100
        return [float(value) for value in picked[mask]]
