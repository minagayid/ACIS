"""Does a pretrained text encoder read bark-unit sequences better than counts?

The existing language-model work asks whether symbol sequences are predictable
(n-gram perplexity) and whether their order carries information. This module asks
the adjacent question with a stronger tool: hand the ordered symbol string to an
open, pretrained sentence encoder (model2vec static embeddings, distilled from a
sentence-transformer) and compare it, on identical folds, against an order-blind
unigram bag and against the same encoder reading a shuffled sequence.

Three rules keep the comparison honest:

* folds hold out whole dogs, so a model cannot learn an individual's microphone;
* every feature set is scored on the same fold assignment, with the majority-class
  baseline next to it;
* the order-shuffled control uses the same encoder and the same folds, so if the
  encoder only exploits symbol frequencies the shuffled score will match it.

The corpus is CC BY-NC-SA 4.0 and is never committed: this module reads the
metadata table, returns aggregate numbers, and writes no per-clip rows.
"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from acis.evaluation.metrics import balanced_accuracy, macro_f1
from acis.models.linear import SoftmaxRegression

LICENCE = "CC-BY-NC-SA-4.0"
ENCODER_NAME = "minishlab/potion-base-8M"


@dataclass(frozen=True)
class SequenceUnit:
    """One bark unit: its dog, its label, and the symbols the authors assigned."""

    unit_id: str
    dog: str
    label: str
    symbols: tuple[str, ...]


def load_units(
    metadata_tsv: str | Path,
    *,
    task: str = "age_group",
    dogs: tuple[int, int] | None = None,
    limit: int | None = None,
) -> list[SequenceUnit]:
    """Read the corpus metadata table into sequence units.

    `task` selects the label: `age_group` (the reported negative result) or
    `breed`. Rows without a transcript or without the label are dropped, because a
    sequence model cannot learn from an empty sequence.
    """

    if task not in {"age_group", "breed"}:
        raise ValueError("task must be 'age_group' or 'breed'")
    units: list[SequenceUnit] = []
    with open(metadata_tsv, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            dog = row.get("dog_id", "")
            if dogs is not None:
                try:
                    number = int(dog.rsplit("_", 1)[-1])
                except ValueError:
                    continue
                if not (dogs[0] <= number <= dogs[1]):
                    continue
            label = (row.get(task) or "").strip()
            symbols = tuple((row.get("gmm_transcript_full") or "").split())
            if not label or not symbols:
                continue
            units.append(SequenceUnit(
                unit_id=f"{dog}:{row.get('barkseq_id', '')}:{row.get('bark_unit_id', '')}",
                dog=dog,
                label=label,
                symbols=symbols,
            ))
            if limit is not None and len(units) >= limit:
                break
    if not units:
        raise ValueError("no usable rows: check the column names and the dog range")
    return units


def shuffled(units: Iterable[SequenceUnit], *, seed: int = 20261223) -> list[SequenceUnit]:
    """The same symbols in a random order, per unit: the control that keeps order honest."""

    generator = random.Random(seed)
    result = []
    for unit in units:
        symbols = list(unit.symbols)
        generator.shuffle(symbols)
        result.append(replace(unit, symbols=tuple(symbols)))
    return result


class UnigramBag:
    """Order-blind baseline: normalised counts over symbols."""

    name = "unigram-bag"

    def fit(self, units: Sequence[SequenceUnit]) -> "UnigramBag":
        vocabulary = sorted({symbol for unit in units for symbol in unit.symbols})
        self.index = {symbol: position for position, symbol in enumerate(vocabulary)}
        return self

    def encode(self, units: Sequence[SequenceUnit]) -> np.ndarray:
        matrix = np.zeros((len(units), len(self.index)), dtype=np.float64)
        for row, unit in enumerate(units):
            for symbol in unit.symbols:
                position = self.index.get(symbol)
                if position is not None:
                    matrix[row, position] += 1.0
            total = matrix[row].sum()
            if total:
                matrix[row] /= total
        return matrix


class StaticTextEncoder:
    """A pretrained sentence encoder reading the symbol string as text.

    model2vec static embeddings are a distillation of a sentence-transformer into
    a token table plus mean pooling: no attention at inference, about 160 MB of
    memory, and fast enough to embed a whole corpus on one CPU core. That is what
    makes it usable here; a transformer encoder would not fit this machine.
    """

    name = "static-text-encoder"

    def __init__(self, model_name: str = ENCODER_NAME) -> None:
        from model2vec import StaticModel  # optional dependency

        self.model = StaticModel.from_pretrained(model_name)
        self.model_name = model_name

    def fit(self, units: Sequence[SequenceUnit]) -> "StaticTextEncoder":
        return self

    def encode(self, units: Sequence[SequenceUnit]) -> np.ndarray:
        texts = [" ".join(unit.symbols) for unit in units]
        return np.asarray(self.model.encode(texts), dtype=np.float64)


class TransformerTextEncoder:
    """An order-aware encoder: MiniLM (6 layers, 384-d) through ONNX Runtime.

    A static encoder pools token vectors, so by construction it cannot see order -
    which is why its shuffled score equals its ordered score exactly. This one runs
    attention, so the control can actually fail. The quantised ONNX export is 22 MB
    and needs no torch, which is what lets it run in this machine's memory.

    Files are fetched once (they are not committed):

        mkdir -p data/models/minilm
        curl -L -o data/models/minilm/model_quantized.onnx \
          https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx
        curl -L -o data/models/minilm/tokenizer.json \
          https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/tokenizer.json
    """

    name = "minilm-onnx"

    def __init__(self, model_path: str | Path = "data/models/minilm/model_quantized.onnx",
                 tokenizer_path: str | Path = "data/models/minilm/tokenizer.json",
                 batch_size: int = 64) -> None:
        import onnxruntime  # optional dependency
        from tokenizers import Tokenizer  # optional dependency

        if not Path(model_path).exists() or not Path(tokenizer_path).exists():
            raise FileNotFoundError(
                "MiniLM ONNX files are missing; see the docstring for the two curl commands"
            )
        self.session = onnxruntime.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.tokenizer.enable_truncation(max_length=64)
        self.batch_size = batch_size
        self.model_name = str(model_path)

    def fit(self, units: Sequence[SequenceUnit]) -> "TransformerTextEncoder":
        return self

    def encode(self, units: Sequence[SequenceUnit]) -> np.ndarray:
        import numpy as _np

        texts = [" ".join(unit.symbols) for unit in units]
        rows: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [self.tokenizer.encode(text) for text in texts[start:start + self.batch_size]]
            width = max(len(item.ids) for item in batch)
            ids = _np.zeros((len(batch), width), dtype=_np.int64)
            mask = _np.zeros_like(ids)
            for row, item in enumerate(batch):
                ids[row, :len(item.ids)] = item.ids
                mask[row, :len(item.ids)] = 1
            feed = {"input_ids": ids, "attention_mask": mask,
                    "token_type_ids": _np.zeros_like(ids)}
            hidden = self.session.run(None, feed)[0]
            weights = mask[:, :, None].astype(_np.float64)
            pooled = (hidden * weights).sum(axis=1) / _np.clip(weights.sum(axis=1), 1, None)
            pooled /= _np.clip(_np.linalg.norm(pooled, axis=1, keepdims=True), 1e-9, None)
            rows.append(pooled)
        return _np.vstack(rows)


class CachedMatrix:
    """A precomputed feature matrix, so an expensive encoder runs once, not per fold."""

    name = "cached"

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix

    def fit(self, units: Sequence[SequenceUnit]) -> "CachedMatrix":
        if len(units) != len(self.matrix):
            raise ValueError("matrix rows must match the units")
        return self

    def encode(self, units: Sequence[SequenceUnit]) -> np.ndarray:
        return self.matrix


def dog_folds(units: Sequence[SequenceUnit], *, folds: int = 5, seed: int = 20261223) -> list[list[str]]:
    """Whole-dog folds. Every fold is a disjoint set of dogs, never clips."""

    dogs = sorted({unit.dog for unit in units})
    random.Random(seed).shuffle(dogs)
    buckets: list[list[str]] = [[] for _ in range(folds)]
    for position, dog in enumerate(dogs):
        buckets[position % folds].append(dog)
    return buckets


def _dog_level(
    units: Sequence[SequenceUnit], truth: list[str], probabilities: np.ndarray, labels: list[str]
) -> float:
    """Average the per-unit probabilities inside a dog, then take the top label."""

    by_dog: dict[str, list[int]] = {}
    for position, unit in enumerate(units):
        by_dog.setdefault(unit.dog, []).append(position)
    correct = 0
    for dog, positions in by_dog.items():
        mean = probabilities[positions].mean(axis=0)
        predicted = labels[int(np.argmax(mean))]
        correct += int(predicted == truth[positions[0]])
    return correct / len(by_dog)


def evaluate(
    units: Sequence[SequenceUnit],
    encoder_factory,
    *,
    folds: int = 5,
    epochs: int = 160,
) -> dict[str, float]:
    """Cross-validate one encoder over whole dogs and report both levels."""

    labels = sorted({unit.label for unit in units})
    assignments = dog_folds(units, folds=folds)
    # The encoder is unsupervised, so it is fitted once over all units and only the
    # supervised model is re-fitted per fold. No label crosses a fold boundary.
    encoder = encoder_factory().fit(units)
    matrix = encoder.encode(units)
    dog_index = [unit.dog for unit in units]
    truth: list[str] = []
    predicted: list[str] = []
    probabilities: list[np.ndarray] = []
    held_out_units: list[SequenceUnit] = []
    for fold in assignments:
        held = set(fold)
        train_idx = [index for index, dog in enumerate(dog_index) if dog not in held]
        test_idx = [index for index, dog in enumerate(dog_index) if dog in held]
        if not train_idx or not test_idx:
            continue
        model = SoftmaxRegression(epochs=epochs).fit(
            matrix[train_idx].tolist(), [units[index].label for index in train_idx]
        )
        probabilities.append(model.predict_proba(matrix[test_idx].tolist()))
        predicted.extend(model.predict(matrix[test_idx].tolist()))
        truth.extend(units[index].label for index in test_idx)
        held_out_units.extend(units[index] for index in test_idx)
    if not truth:
        raise ValueError("no fold produced a test set")
    stacked = np.vstack(probabilities)
    majority = max(set(truth), key=truth.count)
    return {
        "units": len(truth),
        "dogs": len({unit.dog for unit in held_out_units}),
        "macro_f1": round(macro_f1(truth, predicted, labels), 4),
        "balanced_accuracy": round(balanced_accuracy(truth, predicted, labels), 4),
        "accuracy": round(sum(1 for a, b in zip(truth, predicted) if a == b) / len(truth), 4),
        "dog_level_accuracy": round(_dog_level(held_out_units, truth, stacked, labels), 4),
        "majority_macro_f1": round(macro_f1(truth, [majority] * len(truth), labels), 4),
        "majority_dog_level_accuracy": round(
            sum(1 for dog in {unit.dog for unit in held_out_units}
                if next(unit.label for unit in held_out_units if unit.dog == dog) == majority)
            / max(1, len({unit.dog for unit in held_out_units})), 4),
        "labels": labels,
    }


def compare(units: Sequence[SequenceUnit], *, folds: int = 5, epochs: int = 160) -> dict[str, object]:
    """Run the three feature sets and the shuffled control on identical folds."""

    report: dict[str, object] = {
        "licence": LICENCE,
        "encoder": ENCODER_NAME,
        "folds": folds,
        "units": len(units),
        "dogs": len({unit.dog for unit in units}),
        "labels": sorted({unit.label for unit in units}),
    }
    report["unigram_bag"] = evaluate(units, lambda: UnigramBag(), folds=folds, epochs=epochs)
    report["encoder_ordered"] = evaluate(units, lambda: StaticTextEncoder(), folds=folds, epochs=epochs)
    report["encoder_shuffled"] = evaluate(
        shuffled(units), lambda: StaticTextEncoder(), folds=folds, epochs=epochs)
    try:
        report["transformer_ordered"] = evaluate(
            units, lambda: TransformerTextEncoder(), folds=folds, epochs=epochs)
        report["transformer_shuffled"] = evaluate(
            shuffled(units), lambda: TransformerTextEncoder(), folds=folds, epochs=epochs)
    except (ImportError, FileNotFoundError) as exc:
        report["transformer_note"] = f"skipped: {exc}"
    return report


def render(report: dict[str, object]) -> str:
    def row(name: str) -> str:
        block = report[name]
        return (
            f"| {name} | {block['macro_f1']:.3f} | {block['balanced_accuracy']:.3f} | "
            f"{block['accuracy']:.3f} | {block['dog_level_accuracy']:.3f} |"
        )

    base = report["unigram_bag"]
    lines = [
        "# Pretrained encoder on bark-unit sequences",
        "",
        f"Corpus: canine bark units, {report['licence']}, {report['units']} units from "
        f"{report['dogs']} dogs, labels {', '.join(report['labels'])}.",
        f"Encoders: {report['encoder']}.",
        f"Folds: {report['folds']}, whole dogs held out.",
        "",
        "| Feature set | macro-F1 | balanced acc. | acc. | dog-level acc. |",
        "| --- | ---: | ---: | ---: | ---: |",
        row("unigram_bag"),
        row("encoder_ordered"),
        row("encoder_shuffled"),
        *([row("transformer_ordered"), row("transformer_shuffled")]
          if "transformer_ordered" in report else []),
        f"| majority baseline | {base['majority_macro_f1']:.3f} | - | - | "
        f"{base['majority_dog_level_accuracy']:.3f} |",
        "",
        "`unigram_bag` is order-blind by definition. A static encoder pools token vectors, so "
        "`encoder_ordered` and `encoder_shuffled` matching exactly is the expected outcome, not "
        "a bug: it confirms the control is wired correctly. `transformer_*` runs attention, so "
        "its ordered and shuffled rows are allowed to differ - the gap between them is the part "
        "of the score that comes from sequence rather than from which symbols appear.",
    ]
    return "\n".join(lines) + "\n"


def write(path_md: str | Path, path_json: str | Path, report: dict[str, object]) -> None:
    Path(path_md).write_text(render(report), encoding="utf-8")
    Path(path_json).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
