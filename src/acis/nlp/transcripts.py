"""Symbolic bark-unit transcripts as token sequences.

The canine corpus ships an "Elemental Dog Bark Unit" (EDBU) transcript for every
bark unit: the authors' Gaussian-mixture segmentation of the unit into a short
sequence of elemental symbols (``"1 1 3 3 3 3 3"``). Treating those symbols as
tokens makes the corpus usable for language modelling - the same tools used on
text, applied to a non-human signal, with no claim that the symbols are words.

This module only handles tokenization and corpus statistics; the models live in
``acis.nlp.ngram``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

BOS = "<s>"
EOS = "</s>"


@dataclass(frozen=True)
class Vocabulary:
    itos: tuple[str, ...]

    @classmethod
    def build(cls, sequences: Iterable[Sequence[str]], *, min_count: int = 1) -> "Vocabulary":
        counts: dict[str, int] = {BOS: 1, EOS: 1}
        for sequence in sequences:
            for token in sequence:
                counts[token] = counts.get(token, 0) + 1
        kept = sorted(token for token, count in counts.items() if count >= min_count)
        return cls(itos=tuple(kept))

    @property
    def stoi(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.itos)}

    @property
    def size(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        index = self.stoi
        return [index[token] for token in tokens if token in index]

    def decode(self, ids: Sequence[int]) -> list[str]:
        return [self.itos[i] for i in ids if 0 <= i < len(self.itos)]


@dataclass(frozen=True)
class CorpusStatistics:
    units: int
    tokens: int
    vocabulary: int
    mean_length: float
    median_length: float
    longest: int
    distinct_bigrams: int
    distinct_trigrams: int
    top_tokens: tuple[tuple[str, int], ...]


def corpus_statistics(sequences: Iterable[Sequence[str]]) -> CorpusStatistics:
    sequences = [list(sequence) for sequence in sequences]
    counts: dict[str, int] = {}
    bigrams: set[tuple[str, str]] = set()
    trigrams: set[tuple[str, str, str]] = set()
    lengths = [len(sequence) for sequence in sequences]
    for sequence in sequences:
        for token in sequence:
            counts[token] = counts.get(token, 0) + 1
        for index in range(len(sequence) - 1):
            bigrams.add((sequence[index], sequence[index + 1]))
        for index in range(len(sequence) - 2):
            trigrams.add((sequence[index], sequence[index + 1], sequence[index + 2]))
    ordered = sorted(lengths)
    median = ordered[len(ordered) // 2] if ordered else 0
    return CorpusStatistics(
        units=len(sequences),
        tokens=sum(lengths),
        vocabulary=len(counts),
        mean_length=round(sum(lengths) / len(lengths), 3) if lengths else 0.0,
        median_length=float(median),
        longest=max(lengths) if lengths else 0,
        distinct_bigrams=len(bigrams),
        distinct_trigrams=len(trigrams),
        top_tokens=tuple(sorted(counts.items(), key=lambda item: item[1], reverse=True)[:10]),
    )


def shuffled(sequence: Sequence[str], *, seed: int) -> list[str]:
    """Token-order control: same tokens, order destroyed."""

    import random

    tokens = list(sequence)
    random.Random(seed).shuffle(tokens)
    return tokens
